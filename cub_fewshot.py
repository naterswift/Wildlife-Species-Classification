"""Label-budget study on CUB-200-2011: accuracy as a function of labels per species.

Stages, in order (each one skips runs that are already recorded in <out>/runs.jsonl):
  prepare    download CUB, write manifest.csv and the k-shot splits every method shares
  features   cache frozen features (and CLIP text embeddings) for each backbone
  zeroshot   CLIP zero-shot from species names (k = 0)
  probe      linear probes on cached features for every (k, seed)
  finetune   end-to-end training: --model resnet50 (ImageNet init) or smallcnn (from scratch)
  all        every stage above; training goes seed by seed and starts with a time estimate

Example:  python cub_fewshot.py all --data ./data --out ./results
"""
import argparse
import contextlib
import csv
import json
import math
import subprocess
import tarfile
import time
import urllib.request
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import f1_score

CUB_URL = "https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# "bird" is the template the CLIP authors published for Birdsnap; it is fixed as the primary
# prompt before any test accuracy is seen. The other two are reported as an ablation only.
PROMPTS = {
    "bird": "a photo of a {}, a type of bird.",
    "photo": "a photo of a {}.",
    "name": "{}",
}
PRIMARY_PROMPT = "bird"

# OpenAI's CLIP weights were trained with QuickGELU and need the "-quickgelu" model definitions.
OPEN_CLIP_MODELS = {
    "clip_vitb16": ("ViT-B-16-quickgelu", "openai"),
    "clip_vitb32": ("ViT-B-32-quickgelu", "openai"),
    "clip_vitl14": ("ViT-L-14-quickgelu", "openai"),
    "bioclip": ("hf-hub:imageomics/bioclip", None),
}
DINOV2_MODELS = ("dinov2_vits14", "dinov2_vitb14", "dinov2_vitl14")
BACKBONES = ("resnet50",) + DINOV2_MODELS + tuple(OPEN_CLIP_MODELS)

# Raised when a backbone's loading code changes; its cached features and the runs built on them
# are then redone automatically. Version 2 of the CLIP models corrected the activation function.
LOADER_VERSION = {"clip_vitb16": 2, "clip_vitb32": 2, "clip_vitl14": 2}

# Strongest first: cross-validation ties resolve toward more regularization.
LAMBDAS = (1.0, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7)

TRAIN_RECIPES = {
    "resnet50": dict(method="finetune", epochs=30, min_steps=500, batch=32, lr=1e-3, head_lr_mult=10.0,
                     weight_decay=1e-4, label_smoothing=0.0, scale_min=0.35),
    "smallcnn": dict(method="scratch", epochs=60, min_steps=1000, batch=64, lr=5e-2, head_lr_mult=1.0,
                     weight_decay=5e-4, label_smoothing=0.1, scale_min=0.35),
}
CACHE_SIZE = 256
CROP_SIZE = 224

# Ways to run the same training step, in order of preference. They change speed, not the method.
EXECUTION_SETTINGS = (
    dict(name="mixed precision, channels-last", amp=True, channels_last=True, cudnn_benchmark=False),
    dict(name="mixed precision, channels-last, cuDNN autotuner", amp=True, channels_last=True, cudnn_benchmark=True),
    dict(name="mixed precision", amp=True, channels_last=False, cudnn_benchmark=False),
    dict(name="full precision", amp=False, channels_last=False, cudnn_benchmark=False),
)
CPU_EXECUTION = dict(name="full precision, channels-last", amp=False, channels_last=True, cudnn_benchmark=False)


# ----------------------------------------------------------------------------- data


class Data:
    def __init__(self, out_dir):
        out_dir = Path(out_dir)
        manifest = out_dir / "manifest.csv"
        if not manifest.exists():
            raise SystemExit(f"{manifest} not found. Run the 'prepare' stage first.")
        with open(manifest, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.paths = [r["path"] for r in rows]
        self.labels = np.array([int(r["label"]) for r in rows])
        self.is_train = np.array([r["is_train"] == "1" for r in rows])
        self.class_names = json.loads((out_dir / "classes.json").read_text(encoding="utf-8"))
        self.n_classes = len(self.class_names)
        self.train_idx = np.flatnonzero(self.is_train)
        self.test_idx = np.flatnonzero(~self.is_train)
        self.splits = json.loads((out_dir / "splits.json").read_text(encoding="utf-8"))

    def kshot(self, seed, k):
        """Manifest rows of the k-shot training set. Sets are nested in k for a given seed."""
        if str(seed) not in self.splits:
            raise SystemExit(f"No split for seed {seed}. Re-run 'prepare' with --seeds including it.")
        per_class = self.splits[str(seed)]
        return np.sort(np.concatenate([np.asarray(order[:k], dtype=np.int64) for order in per_class]))


def find_cub_root(data_dir):
    for candidate in (data_dir, data_dir / "CUB_200_2011"):
        if (candidate / "images.txt").exists():
            return candidate
    return None


def download_cub(data_dir):
    data_dir.mkdir(parents=True, exist_ok=True)
    archive = data_dir / "CUB_200_2011.tgz"
    if not archive.exists():
        print(f"Downloading CUB-200-2011 (about 1.1 GB) to {archive}")
        partial = archive.with_suffix(".part")

        request = urllib.request.Request(CUB_URL, headers={"User-Agent": "cub-fewshot-course-project"})
        try:
            with urllib.request.urlopen(request) as response, open(partial, "wb") as f:
                total, done = int(response.headers.get("Content-Length", 0)), 0
                while chunk := response.read(1 << 22):
                    f.write(chunk)
                    done += len(chunk)
                    if total and done * 10 // total != (done - len(chunk)) * 10 // total:
                        print(f"  {100 * done // total}%", flush=True)
        except OSError as error:
            raise SystemExit(f"Download failed ({error}). Download {CUB_URL} in a browser, "
                             f"put the file at {archive}, and run 'prepare' again.")
        partial.rename(archive)
    print("Extracting archive")
    with tarfile.open(archive) as tar:
        tar.extractall(data_dir, filter="data")


def read_pairs(path):
    with open(path, encoding="utf-8") as f:
        return [line.rstrip("\n").split(" ", 1) for line in f if line.strip()]


def display_name(cub_class):
    return cub_class.split(".", 1)[-1].replace("_", " ")


def cmd_prepare(args):
    data_dir, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    root = find_cub_root(data_dir)
    if root is None:
        download_cub(data_dir)
        root = find_cub_root(data_dir)
        if root is None:
            raise SystemExit(f"Could not find images.txt under {data_dir} after extraction.")

    rel_paths = dict(read_pairs(root / "images.txt"))
    labels = {i: int(c) - 1 for i, c in read_pairs(root / "image_class_labels.txt")}
    is_train = {i: flag == "1" for i, flag in read_pairs(root / "train_test_split.txt")}
    class_names = [display_name(name) for _, name in sorted(read_pairs(root / "classes.txt"), key=lambda p: int(p[0]))]

    image_ids = sorted(rel_paths, key=int)
    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image_id", "path", "label", "is_train"])
        for i in image_ids:
            writer.writerow([i, str((root / "images" / rel_paths[i]).resolve()), labels[i], int(is_train[i])])
    (out / "classes.json").write_text(json.dumps(class_names, indent=1), encoding="utf-8")

    row_labels = np.array([labels[i] for i in image_ids])
    row_train = np.array([is_train[i] for i in image_ids])
    splits_path = out / "splits.json"
    splits = json.loads(splits_path.read_text(encoding="utf-8")) if splits_path.exists() else {}
    for seed in args.seeds:
        if str(seed) in splits:
            continue
        rng = np.random.default_rng(seed)
        splits[str(seed)] = [
            rng.permutation(np.flatnonzero(row_train & (row_labels == c))).tolist() for c in range(len(class_names))
        ]
    splits_path.write_text(json.dumps(splits), encoding="utf-8")

    per_class = np.bincount(row_labels[row_train], minlength=len(class_names))
    per_class_test = np.bincount(row_labels[~row_train], minlength=len(class_names))
    print(f"{len(image_ids)} images, {len(class_names)} classes, {row_train.sum()} train / {(~row_train).sum()} test")
    print(f"Training images per class: min {per_class.min()}, max {per_class.max()}  "
          f"(a label budget above {per_class.min()} is not available for every class)")
    print(f"Test images per class: min {per_class_test.min()}, max {per_class_test.max()}")
    print(f"Splits written for seeds {sorted(int(s) for s in splits)} -> {splits_path}")


# -------------------------------------------------------------------------- metrics


def score(y_true, y_pred, n_classes):
    hits = np.bincount(y_true[y_true == y_pred], minlength=n_classes)
    support = np.bincount(y_true, minlength=n_classes)
    recall = hits[support > 0] / support[support > 0]
    worst = np.sort(recall)[: max(1, len(recall) // 10)]
    return {
        "acc": float((y_true == y_pred).mean()),
        "macro_f1": float(f1_score(y_true, y_pred, labels=np.arange(n_classes), average="macro", zero_division=0)),
        "worst10_recall": float(worst.mean()),
    }


def loader_version(model):
    return LOADER_VERSION.get(model, 1)


def finished_runs(out):
    """Ids of runs whose latest record was made with the current loader for its backbone."""
    path = Path(out) / "runs.jsonl"
    if not path.exists():
        return set()
    latest = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            run = json.loads(line)
            latest[run["run_id"]] = run
    return {rid for rid, run in latest.items() if run.get("loader", 1) == loader_version(run["model"])}


def record(out, run, y_true, y_pred, n_classes):
    out = Path(out)
    (out / "preds").mkdir(parents=True, exist_ok=True)
    np.save(out / "preds" / f"{run['run_id']}.npy", y_pred.astype(np.int16))
    run = {**run, **score(y_true, y_pred, n_classes), "loader": loader_version(run["model"]),
           "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(out / "runs.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(run) + "\n")
    print(f"  {run['run_id']:<46} acc {100 * run['acc']:5.1f}  macro-F1 {100 * run['macro_f1']:5.1f}  "
          f"worst-10% {100 * run['worst10_recall']:5.1f}  ({run.get('seconds', 0):.0f}s)", flush=True)


def k_tag(k):
    return "all" if k is None else str(k)


def run_id(method, model, k, seed):
    return f"{method}-{model}__k{k_tag(k)}__s{seed}"


# ------------------------------------------------------------------------- backbones


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def autocast(device, enabled=True):
    if enabled and device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.float16)
    return contextlib.nullcontext()


def imagenet_preprocess(interpolation):
    import torchvision.transforms as T

    return T.Compose([
        T.Resize(256, interpolation=interpolation),
        T.CenterCrop(CROP_SIZE),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def load_backbone(name, args):
    """Returns (image_encoder, preprocess, text_encoder_or_None). Encoders map a batch to features."""
    import torchvision
    from torchvision.transforms import InterpolationMode

    pretrained = not args.random_weights
    if name == "resnet50":
        weights = torchvision.models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        model = torchvision.models.resnet50(weights=weights)
        model.fc = nn.Identity()
        return model, imagenet_preprocess(InterpolationMode.BILINEAR), None
    if name in DINOV2_MODELS:
        local = Path(args.dinov2_repo).exists()
        model = torch.hub.load(args.dinov2_repo, name, source="local" if local else "github",
                               pretrained=pretrained, trust_repo=True)
        return model, imagenet_preprocess(InterpolationMode.BICUBIC), None
    if name in OPEN_CLIP_MODELS:
        import open_clip

        arch, tag = OPEN_CLIP_MODELS[name]
        if not pretrained:
            arch, tag = ("ViT-B-16" if arch.startswith("hf-hub:") else arch), None
        with warnings.catch_warnings():
            # open_clip only warns when weights and activation function disagree; the features are then quietly worse.
            warnings.filterwarnings("error", message="QuickGELU mismatch")
            model, _, preprocess = open_clip.create_model_and_transforms(arch, pretrained=tag)
        tokenizer = open_clip.get_tokenizer(arch)

        def encode_text(prompts, device):
            return model.encode_text(tokenizer(prompts).to(device))

        model.forward = model.encode_image
        return model, preprocess, encode_text
    raise SystemExit(f"Unknown backbone '{name}'. Choose from: {', '.join(BACKBONES)}")


class ImageList(torch.utils.data.Dataset):
    def __init__(self, paths, transform):
        self.paths, self.transform = paths, transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as img:
            return self.transform(img.convert("RGB"))


def image_loader(paths, transform, batch, workers):
    return torch.utils.data.DataLoader(ImageList(paths, transform), batch_size=batch, num_workers=workers,
                                       shuffle=False, pin_memory=torch.cuda.is_available())


def cmd_features(args):
    data, out, device = Data(args.out), Path(args.out), pick_device(args.device)
    feature_dir = out / "features"
    feature_dir.mkdir(exist_ok=True)
    for name in args.backbones:
        target = feature_dir / f"{name}.npy"
        if target.exists() and not args.force:
            if cached_loader_version(target) == loader_version(name):
                print(f"{name}: features already cached")
                continue
            print(f"{name}: cached features were made by an older version of this script and will be redone")
        print(f"{name}: extracting features for {len(data.paths)} images on {device}")
        model, preprocess, encode_text = load_backbone(name, args)
        model = model.to(device).eval()
        chunks, start = [], time.time()
        loader = image_loader(data.paths, preprocess, args.batch, args.workers)
        with torch.inference_mode():
            for i, images in enumerate(loader):
                with autocast(device):
                    chunks.append(model(images.to(device, non_blocking=True)).float().cpu())
                if (i + 1) % 20 == 0:
                    done = (i + 1) * args.batch
                    print(f"  {done}/{len(data.paths)}  ({done / (time.time() - start):.0f} img/s)", flush=True)
            if encode_text is not None:
                for prompt_name, template in PROMPTS.items():
                    prompts = [template.format(c) for c in data.class_names]
                    text = torch.cat([encode_text(prompts[j:j + 100], device).float().cpu()
                                      for j in range(0, len(prompts), 100)])
                    np.save(feature_dir / f"{name}__text_{prompt_name}.npy", text.numpy())
        features = torch.cat(chunks).numpy().astype(np.float32)
        np.save(target, features)
        info = {"test_run": args.random_weights, "loader": loader_version(name)}
        (feature_dir / f"{name}.json").write_text(json.dumps(info), encoding="utf-8")
        print(f"  saved {features.shape} in {time.time() - start:.0f}s")
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()


def cached_loader_version(feature_path):
    info = feature_path.with_suffix(".json")
    return json.loads(info.read_text(encoding="utf-8")).get("loader", 1) if info.exists() else None


def load_features(out, name, n_rows):
    path = Path(out) / "features" / f"{name}.npy"
    redo = f"Run: python cub_fewshot.py features --backbones {name} --out {out}"
    if not path.exists():
        raise SystemExit(f"{path} not found. {redo}")
    if cached_loader_version(path) != loader_version(name):
        raise SystemExit(f"{path} was made by an older version of this script. {redo}")
    features = np.load(path)
    if len(features) != n_rows:
        raise SystemExit(f"{path} has {len(features)} rows but the manifest has {n_rows}. {redo} --force")
    test_run = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))["test_run"]
    return torch.from_numpy(features), test_run


def unit(x):
    return F.normalize(x.float(), dim=-1)


# -------------------------------------------------------------------------- zero-shot


def cmd_zeroshot(args):
    data, out, done = Data(args.out), Path(args.out), finished_runs(args.out)
    y_test = data.labels[data.test_idx]
    for name in args.backbones:
        if name not in OPEN_CLIP_MODELS:
            continue
        features, test_run = load_features(out, name, len(data.paths))
        test = unit(features[data.test_idx])
        for prompt_name in PROMPTS:
            rid = run_id(f"zeroshot_{prompt_name}", name, 0, 0)
            if rid in done and not args.force:
                continue
            text = unit(torch.from_numpy(np.load(out / "features" / f"{name}__text_{prompt_name}.npy")))
            pred = (test @ text.T).argmax(1).numpy()
            record(out, dict(run_id=rid, method="zeroshot", model=name, prompt=prompt_name, k="0", seed=0,
                             labels_per_class=0.0, test_run=test_run, seconds=0.0), y_test, pred, data.n_classes)


# ----------------------------------------------------------------------- linear probe


def fit_probe(x, y, n_classes, lam, init=None, anchor=None, max_iter=500):
    """Multinomial logistic regression: mean cross-entropy + lam/2 * ||W - anchor||^2 (anchor defaults to 0)."""
    if init is None:
        weight = torch.zeros(n_classes, x.shape[1], device=x.device, dtype=x.dtype)
        bias = torch.zeros(n_classes, device=x.device, dtype=x.dtype)
    else:
        weight, bias = init[0].clone(), init[1].clone()
    weight.requires_grad_(True)
    bias.requires_grad_(True)
    reference = torch.zeros_like(weight) if anchor is None else anchor
    optimizer = torch.optim.LBFGS([weight, bias], lr=1.0, max_iter=max_iter, history_size=20,
                                  tolerance_grad=1e-6, tolerance_change=1e-10, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = F.cross_entropy(x @ weight.T + bias, y) + 0.5 * lam * (weight - reference).pow(2).sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    return weight.detach(), bias.detach()


def stratified_folds(y, n_folds, rng):
    fold = np.empty(len(y), dtype=np.int64)
    for c in np.unique(y):
        members = rng.permutation(np.flatnonzero(y == c))
        fold[members] = np.arange(len(members)) % n_folds
    return fold


def choose_lambda(x, y, n_classes, shots, seed, anchor=None):
    """Pick the regularization strength by cross-validation inside the labeled support set only."""
    if shots < 2:
        # One label per class leaves nothing to validate on. At the strongest setting the probe
        # reduces to a nearest-class-mean classifier, which needs no tuning.
        return LAMBDAS[0], None
    n_folds = min(5, shots)
    fold = torch.from_numpy(stratified_folds(y.cpu().numpy(), n_folds, np.random.default_rng(seed))).to(x.device)
    correct = np.zeros(len(LAMBDAS))
    for f in range(n_folds):
        train, held_out = fold != f, fold == f
        init = None if anchor is None else (anchor, torch.zeros(n_classes, device=x.device))
        for j, lam in enumerate(LAMBDAS):
            init = fit_probe(x[train], y[train], n_classes, lam, init, anchor)
            correct[j] += ((x[held_out] @ init[0].T + init[1]).argmax(1) == y[held_out]).sum().item()
    return LAMBDAS[int(np.argmax(correct))], (correct / len(y)).round(4).tolist()


def cmd_probe(args):
    data, out, device = Data(args.out), Path(args.out), pick_device(args.device)
    done = finished_runs(out)
    y_all = torch.from_numpy(data.labels)
    y_test = data.labels[data.test_idx]
    for name in args.backbones:
        features, test_run = load_features(out, name, len(data.paths))
        features = unit(features).to(device)
        variants = [("probe", None)]
        if args.textinit and name in OPEN_CLIP_MODELS:
            text = unit(torch.from_numpy(np.load(out / "features" / f"{name}__text_{PRIMARY_PROMPT}.npy")))
            variants.append(("probe_textinit", (100.0 * text).to(device)))
        for method, anchor in variants:
            for seed in args.seeds:
                for k in args.ks:
                    rid = run_id(method, name, k, seed)
                    if rid in done and not args.force:
                        continue
                    start = time.time()
                    idx = data.kshot(seed, k)
                    x, y = features[idx], y_all[idx].to(device)
                    shots = int(np.bincount(data.labels[idx], minlength=data.n_classes).min())
                    lam, cv_acc = choose_lambda(x, y, data.n_classes, shots, seed, anchor)
                    init = None if anchor is None else (anchor, torch.zeros(data.n_classes, device=device))
                    weight, bias = fit_probe(x, y, data.n_classes, lam, init, anchor)
                    pred = (features[data.test_idx] @ weight.T + bias).argmax(1).cpu().numpy()
                    record(out, dict(run_id=rid, method=method, model=name, k=k_tag(k), seed=seed,
                                     labels_per_class=len(idx) / data.n_classes, lam=lam, cv_acc=cv_acc,
                                     test_run=test_run, seconds=time.time() - start),
                           y_test, pred, data.n_classes)


# ------------------------------------------------------------------ end-to-end training


class SmallCNN(nn.Module):
    def __init__(self, n_classes, widths=(32, 64, 128, 256, 512)):
        super().__init__()
        layers = [nn.Conv2d(3, widths[0], 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(widths[0]),
                  nn.ReLU(inplace=True)]
        for c_in, c_out in zip(widths[:-1], widths[1:]):
            layers += [nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out),
                       nn.ReLU(inplace=True), nn.MaxPool2d(2)]
        self.features = nn.Sequential(*layers)
        self.fc = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(widths[-1], n_classes))

    def forward(self, x):
        return self.fc(self.features(x))


def build_model(name, n_classes, random_weights):
    if name == "smallcnn":
        return SmallCNN(n_classes)
    import torchvision

    weights = None if random_weights else torchvision.models.ResNet50_Weights.IMAGENET1K_V1
    model = torchvision.models.resnet50(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, n_classes)
    return model


def build_image_cache(data, path, workers):
    """Decode every image once to a uint8 array [N, 3, 256, 256]: short side resized to 256, centre crop."""
    import torchvision.transforms as T
    from torchvision.transforms import InterpolationMode

    transform = T.Compose([T.Resize(CACHE_SIZE, interpolation=InterpolationMode.BICUBIC),
                           T.CenterCrop(CACHE_SIZE), T.PILToTensor()])
    cache = np.lib.format.open_memmap(path, mode="w+", dtype=np.uint8,
                                      shape=(len(data.paths), 3, CACHE_SIZE, CACHE_SIZE))
    print(f"Building image cache ({cache.nbytes / 1e9:.1f} GB) at {path}")
    row = 0
    for images in image_loader(data.paths, transform, 128, workers):
        cache[row:row + len(images)] = images.numpy()
        row += len(images)
    cache.flush()
    del cache
    # A marker file, not a rename, signals completion: Windows refuses to rename a file that is still mapped.
    path.with_suffix(".done").write_text(f"{len(data.paths)} images", encoding="utf-8")


def random_resized_crop(x, scale_min):
    """Per-sample random crop (area in [scale_min, 1], aspect 3/4..4/3) and horizontal flip, on the device."""
    n, device = x.shape[0], x.device
    area = torch.empty(n, device=device).uniform_(scale_min, 1.0)
    ratio = torch.exp(torch.empty(n, device=device).uniform_(math.log(3 / 4), math.log(4 / 3)))
    half_w = torch.sqrt(area * ratio).clamp(max=1.0)
    half_h = torch.sqrt(area / ratio).clamp(max=1.0)
    flip = torch.where(torch.rand(n, device=device) < 0.5, -1.0, 1.0)
    theta = torch.zeros(n, 2, 3, device=device)
    theta[:, 0, 0] = half_w * flip
    theta[:, 1, 1] = half_h
    theta[:, 0, 2] = (torch.rand(n, device=device) * 2 - 1) * (1 - half_w)
    theta[:, 1, 2] = (torch.rand(n, device=device) * 2 - 1) * (1 - half_h)
    grid = F.affine_grid(theta, (n, 3, CROP_SIZE, CROP_SIZE), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)


def center_crop(x):
    offset = (x.shape[-1] - CROP_SIZE) // 2
    return x[..., offset:offset + CROP_SIZE, offset:offset + CROP_SIZE]


class Normalizer:
    def __init__(self, device):
        self.mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)

    def __call__(self, x, channels_last):
        x = (x - self.mean) / self.std
        return x.contiguous(memory_format=torch.channels_last) if channels_last else x


def training_steps(n_train, recipe):
    return max(recipe["min_steps"], math.ceil(recipe["epochs"] * n_train / recipe["batch"]))


def place_model(model, device, settings):
    model = model.to(device)
    return model.to(memory_format=torch.channels_last) if settings["channels_last"] else model


def make_optimizer(model, recipe):
    head = [p for n, p in model.named_parameters() if n.startswith("fc.")]
    body = [p for n, p in model.named_parameters() if not n.startswith("fc.")]
    return torch.optim.SGD(
        [{"params": body, "lr": recipe["lr"]}, {"params": head, "lr": recipe["lr"] * recipe["head_lr_mult"]}],
        momentum=0.9, nesterov=True, weight_decay=recipe["weight_decay"])


def training_step(model, optimizer, scaler, normalize, images, labels, recipe, settings):
    """One SGD step on a batch of uint8 images that is already on the training device."""
    images = normalize(random_resized_crop(images.float() / 255, recipe["scale_min"]), settings["channels_last"])
    with autocast(images.device, settings["amp"]):
        loss = F.cross_entropy(model(images), labels, label_smoothing=recipe["label_smoothing"])
    optimizer.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    return loss


def gradient_scaler(device, settings):
    return torch.amp.GradScaler("cuda", enabled=settings["amp"] and device.type == "cuda")


def training_speed(model_name, n_classes, recipe, device, settings, warmup=5, timed=10):
    """Images per second and peak GPU memory (GB) of real training steps on random images."""
    torch.backends.cudnn.benchmark = settings["cudnn_benchmark"]
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    model = place_model(build_model(model_name, n_classes, random_weights=True), device, settings)
    optimizer, scaler, normalize = make_optimizer(model, recipe), gradient_scaler(device, settings), Normalizer(device)
    images = torch.randint(0, 256, (recipe["batch"], 3, CACHE_SIZE, CACHE_SIZE), dtype=torch.uint8)
    labels = torch.randint(0, n_classes, (recipe["batch"],))
    model.train()
    for i in range(warmup + timed):
        if i == warmup:
            if device.type == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
        training_step(model, optimizer, scaler, normalize, images.to(device), labels.to(device), recipe, settings)
    if device.type == "cuda":
        torch.cuda.synchronize()
    rate = timed * recipe["batch"] / (time.perf_counter() - start)
    return rate, torch.cuda.max_memory_reserved() / 2**30 if device.type == "cuda" else 0.0


def gpu_state():
    fields = "driver_version,utilization.gpu,temperature.gpu,power.draw,power.limit,memory.used,memory.total"
    try:
        result = subprocess.run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader"],
                                capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None


def choose_execution(model_name, n_classes, recipe, device):
    """Time the training step under each execution setting and keep the fastest."""
    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info()
        print(f"Speed check for {model_name} on {torch.cuda.get_device_name(0)} "
              f"({total / 2**30:.1f} GB, {free / 2**30:.1f} GB free), batch {recipe['batch']}, "
              f"PyTorch {torch.__version__}, cuDNN {torch.backends.cudnn.version()}:")
        state = gpu_state()
        if state:
            print("  GPU before the check [driver, load, temperature, power draw, power limit, memory used, "
                  f"memory total]: {state}")
    rates = []
    for settings in EXECUTION_SETTINGS:
        try:
            rate, peak = training_speed(model_name, n_classes, recipe, device, settings)
            print(f"  {settings['name']:<50} {rate:7.0f} img/s   peak GPU memory {peak:4.1f} GB", flush=True)
        except RuntimeError as error:
            rate = 0.0
            print(f"  {settings['name']:<50} failed: {str(error).splitlines()[0][:90]}", flush=True)
        rates.append(rate)
    if max(rates) <= 0:
        raise RuntimeError("no execution setting could run a training step")
    index = next(i for i, rate in enumerate(rates) if rate >= 0.9 * max(rates))
    print(f"  -> using: {EXECUTION_SETTINGS[index]['name']}", flush=True)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return dict(EXECUTION_SETTINGS[index], img_per_s=round(rates[index]))


_execution = {}


def execution_settings(model_name, n_classes, recipe, device):
    """Execution settings for a model, speed-checked once per process."""
    if model_name not in _execution:
        settings = dict(CPU_EXECUTION)
        if device.type == "cuda":
            try:
                settings = choose_execution(model_name, n_classes, recipe, device)
            except Exception as error:  # the speed check is a convenience and must never stop the experiment
                settings = dict(EXECUTION_SETTINGS[0])
                print(f"Speed check failed ({error}); using: {settings['name']}")
        else:
            print("Warning: no CUDA GPU found. End-to-end training without one will be very slow.")
        _execution[model_name] = settings
    return _execution[model_name]


def training_recipe(args, model_name):
    recipe = dict(TRAIN_RECIPES[model_name])
    for key in ("epochs", "min_steps", "lr"):
        if getattr(args, key) is not None:
            recipe[key] = getattr(args, key)
    return recipe


def pending_runs(args, model_name, recipe):
    done = finished_runs(args.out)
    return [(seed, k) for seed in args.seeds for k in args.ks
            if args.force or run_id(recipe["method"], model_name, k, seed) not in done]


def training_seconds(data, recipe, runs, settings):
    """Rough time for the given runs at the measured speed; None when no speed was measured."""
    if not settings.get("img_per_s"):
        return None
    images = sum(training_steps(len(data.kshot(seed, k)), recipe) * recipe["batch"] for seed, k in runs)
    return images / settings["img_per_s"]


def duration(seconds):
    minutes = max(1, round(seconds / 60))
    return f"{minutes // 60} h {minutes % 60:02d} min" if minutes >= 60 else f"{minutes} min"


def train_and_predict(model, recipe, x_train, y_train, x_test, device, seed, settings):
    torch.manual_seed(seed)
    normalize = Normalizer(device)
    model = place_model(model, device, settings)
    optimizer, scaler = make_optimizer(model, recipe), gradient_scaler(device, settings)
    steps, batch = training_steps(len(x_train), recipe), recipe["batch"]
    warmup = max(1, steps // 20)

    def schedule(step):
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)

    # Batches are cut from back-to-back permutations so every batch is full even when the
    # training set is smaller than the batch size (batch norm needs full batches at k = 1).
    n_perms = math.ceil(steps * batch / len(x_train))
    order = torch.cat([torch.randperm(len(x_train)) for _ in range(n_perms)])

    # The uint8 image tensors stay in main memory and move to the GPU one batch at a time,
    # which keeps GPU memory use low enough for 6 GB cards.
    model.train()
    started = time.perf_counter()
    for step in range(steps):
        idx = order[step * batch:(step + 1) * batch]
        loss = training_step(model, optimizer, scaler, normalize, x_train[idx].to(device), y_train[idx].to(device),
                             recipe, settings)
        scheduler.step()
        if (step + 1) % 500 == 0:
            rate = (step + 1) * batch / (time.perf_counter() - started)
            print(f"    step {step + 1}/{steps}  loss {loss.item():.3f}  ({rate:.0f} img/s)", flush=True)

    model.eval()
    predictions = []
    with torch.inference_mode():
        for i in range(0, len(x_test), 256):
            images = normalize(center_crop(x_test[i:i + 256]).to(device).float() / 255, settings["channels_last"])
            with autocast(device, settings["amp"]):
                predictions.append(model(images).argmax(1))
    return torch.cat(predictions).cpu().numpy()


def cmd_finetune(args):
    data, out, device = Data(args.out), Path(args.out), pick_device(args.device)
    recipe = training_recipe(args, args.model)
    method = recipe["method"]
    todo = pending_runs(args, args.model, recipe)
    if not todo:
        print(f"{args.model}, seed(s) {' '.join(str(seed) for seed in args.seeds)}: already recorded")
        return
    settings = execution_settings(args.model, data.n_classes, recipe, device)
    torch.backends.cudnn.benchmark = settings["cudnn_benchmark"]

    cache_path = Path(args.image_cache) if args.image_cache else out / f"images_{CACHE_SIZE}.npy"
    if not cache_path.with_suffix(".done").exists():
        build_image_cache(data, cache_path, args.workers)
    cache = np.load(cache_path, mmap_mode="r")
    x_test = torch.from_numpy(cache[data.test_idx])
    y_test = data.labels[data.test_idx]

    for seed, k in todo:
        start = time.time()
        idx = data.kshot(seed, k)
        rid, steps = run_id(method, args.model, k, seed), training_steps(len(idx), recipe)
        estimate = training_seconds(data, recipe, [(seed, k)], settings)
        print(f"  starting {rid}: {steps} steps on {len(idx)} images"
              + (f", about {duration(estimate)}" if estimate else ""), flush=True)
        x_train = torch.from_numpy(cache[idx])
        y_train = torch.from_numpy(data.labels[idx])
        torch.manual_seed(seed)
        model = build_model(args.model, data.n_classes, args.random_weights)
        pred = train_and_predict(model, recipe, x_train, y_train, x_test, device, seed, settings)
        record(out, dict(run_id=rid, method=method, model=args.model, k=k_tag(k), seed=seed,
                         labels_per_class=len(idx) / data.n_classes, steps=steps, recipe=recipe, execution=settings,
                         test_run=args.model == "resnet50" and args.random_weights,
                         seconds=time.time() - start), y_test, pred, data.n_classes)
        del model, x_train
        if device.type == "cuda":
            torch.cuda.empty_cache()


def cmd_all(args):
    for stage in (cmd_prepare, cmd_features, cmd_zeroshot, cmd_probe):
        stage(args)

    data, device, seeds, models = Data(args.out), pick_device(args.device), list(args.seeds), sorted(TRAIN_RECIPES)
    total = 0.0
    for model in models:
        recipe = training_recipe(args, model)
        runs = pending_runs(args, model, recipe)
        if runs:
            settings = execution_settings(model, data.n_classes, recipe, device)
            seconds = training_seconds(data, recipe, runs, settings)
            if seconds:
                total += seconds
                print(f"{model}: {len(runs)} training runs left, about {duration(seconds)} at the measured speed")
    if total:
        print(f"Estimated training time left: about {duration(total)}", flush=True)

    # Seed by seed, so that stopping early still leaves every method with the same seeds.
    for seed in seeds:
        for model in models:
            args.model, args.seeds = model, [seed]
            cmd_finetune(args)
    args.seeds = seeds
    print(f"All stages finished. Next: python make_figures.py --out {args.out}")


# ------------------------------------------------------------------------------- CLI


def parse_k(text):
    return None if text == "all" else int(text)


def main():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--out", default="results", help="folder for the manifest, caches and results")
    common.add_argument("--device", default="auto", help="auto, cuda, mps or cpu")
    common.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    common.add_argument("--ks", type=parse_k, nargs="+", default=[1, 2, 5, 10, 20, None],
                        help="labels per species; 'all' uses the whole training split")
    common.add_argument("--workers", type=int, default=2, help="image-decoding worker processes")
    common.add_argument("--force", action="store_true", help="redo runs that are already recorded")
    common.add_argument("--random-weights", action="store_true",
                        help="skip pretrained-weight downloads; pipeline tests only, the numbers mean nothing")

    backbone_help = "any of: " + ", ".join(BACKBONES)
    default_backbones = ["dinov2_vitb14", "clip_vitb16", "resnet50"]

    data_options = argparse.ArgumentParser(add_help=False)
    data_options.add_argument("--data", default="data", help="folder that holds (or will hold) CUB_200_2011/")

    feature_options = argparse.ArgumentParser(add_help=False)
    feature_options.add_argument("--backbones", nargs="+", default=default_backbones, help=backbone_help)
    feature_options.add_argument("--batch", type=int, default=64, help="images per batch during feature extraction")
    feature_options.add_argument("--dinov2-repo", default="facebookresearch/dinov2",
                                 help="GitHub repo, or a local clone for machines without internet access")

    probe_options = argparse.ArgumentParser(add_help=False)
    probe_options.add_argument("--textinit", action="store_true",
                               help="also fit a CLIP probe that starts at, and is regularized toward, the zero-shot classifier")

    train_options = argparse.ArgumentParser(add_help=False)
    train_options.add_argument("--epochs", type=int, default=None, help="override the recipe's epoch count")
    train_options.add_argument("--min-steps", type=int, default=None,
                               help="override the recipe's minimum number of SGD steps")
    train_options.add_argument("--lr", type=float, default=None,
                               help="override the recipe's base learning rate (the new ResNet-50 head uses 10x this)")
    train_options.add_argument("--image-cache", default=None,
                               help="where to keep the decoded-image cache (2.3 GB for CUB); default <out>/images_256.npy")

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    stages = parser.add_subparsers(dest="stage", required=True)

    stages.add_parser("prepare", parents=[common, data_options]).set_defaults(run=cmd_prepare)
    stages.add_parser("features", parents=[common, feature_options]).set_defaults(run=cmd_features)

    p = stages.add_parser("zeroshot", parents=[common])
    p.add_argument("--backbones", nargs="+", default=["clip_vitb16"], help="CLIP-style backbones with cached features")
    p.set_defaults(run=cmd_zeroshot)

    p = stages.add_parser("probe", parents=[common, probe_options])
    p.add_argument("--backbones", nargs="+", default=default_backbones, help=backbone_help)
    p.set_defaults(run=cmd_probe)

    p = stages.add_parser("finetune", parents=[common, train_options])
    p.add_argument("--model", choices=sorted(TRAIN_RECIPES), required=True)
    p.set_defaults(run=cmd_finetune)

    everything = [common, data_options, feature_options, probe_options, train_options]
    stages.add_parser("all", parents=everything).set_defaults(run=cmd_all)

    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
