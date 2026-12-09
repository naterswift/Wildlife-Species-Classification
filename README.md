# Label-budget study on CUB-200-2011

Code and results for my COMP 5630 course project at Auburn University (Fall 2026), "Few-Shot and Zero-Shot
Foundation Models for Wildlife Species Classification".

How many labeled photos per species does each kind of model need? Every method is trained on the same
k labeled images per species (k = 1, 2, 5, 10, 20, all) and scored on the untouched official test set.

## Results

Top-1 accuracy (%) on the CUB test set, mean ± standard deviation over three seeds.

| Labels per species | 1 | 2 | 5 | 10 | 20 | all (29 or 30) |
|---|---:|---:|---:|---:|---:|---:|
| DINOv2 ViT-B/14, frozen + linear probe | 66.2 ± 1.5 | 74.9 ± 2.6 | 84.2 ± 0.3 | 87.4 ± 0.4 | 89.0 ± 0.2 | 90.0 ± 0.0 |
| CLIP ViT-B/16, frozen + linear probe | 34.2 ± 1.2 | 49.1 ± 2.6 | 65.5 ± 0.4 | 73.3 ± 0.7 | 79.2 ± 0.2 | 81.4 ± 0.0 |
| ResNet-50 (ImageNet), fine-tuned | 18.6 ± 0.6 | 30.4 ± 0.7 | 52.3 ± 0.7 | 67.4 ± 0.6 | 77.0 ± 0.3 | 80.1 ± 0.3 |
| ResNet-50 (ImageNet), frozen + linear probe | 24.5 ± 1.4 | 34.2 ± 2.7 | 49.0 ± 0.9 | 58.5 ± 1.0 | 65.5 ± 0.7 | 68.4 ± 0.1 |
| Small CNN, trained from scratch | 2.0 ± 0.4 | 3.0 ± 0.3 | 5.5 ± 0.2 | 12.0 ± 0.8 | 29.0 ± 0.4 | 45.8 ± 0.2 |

CLIP ViT-B/16 zero-shot, which uses no labels, gets 55.3%.

- A linear probe on frozen DINOv2 features is the most accurate method at every budget. With 5 labels per species it
  reaches 84.2%, more than a ResNet-50 fine-tuned on all 5,994 training images (80.1%).
- A probe on CLIP's own features needs 5 labels per species to pass zero-shot CLIP.
- For the same ResNet-50, freezing is better with 1 or 2 labels per species and fine-tuning is better from 5 upward.
- Average accuracy hides weak species. Zero-shot CLIP gets every test photo wrong for 13 species, and 74% of the
  errors of the 5-label DINOv2 probe are between species that share the last word of their name, such as two gulls.

Macro-F1 and worst-10% recall for every method and budget are in `results/tables/results.md`.

## Files

| File | What it does |
|---|---|
| `cub_fewshot.py` | The experiment: dataset prep, feature caching, CLIP zero-shot, linear probes, ResNet-50 fine-tuning, small CNN from scratch |
| `make_figures.py` | Turns the recorded runs into figures and tables |
| `report_analysis.py` | Recomputes every number quoted in the report and draws its two result figures |
| `run_experiment.ipynb` | Notebook that runs the stages one by one, on Colab or on your own PC |
| `results/runs.jsonl` | One line per finished run: accuracy, macro-F1, worst-10% recall and run time |
| `results/preds/` | The test-set predictions of every run |
| `results/manifest.csv`, `classes.json`, `splits.json` | The image list, the class names and the labeled subsets of each seed |
| `results/figures/`, `results/tables/` | What `make_figures.py` writes |

## On your own NVIDIA GPU

1. Install PyTorch with CUDA support first. For PyTorch 2.15 (Python 3.11 or newer):
   `python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132`
   If that fails, copy the current command from the selector at https://pytorch.org/get-started/locally/
   (your OS, Pip, a CUDA build). On Windows, a plain `pip install torch` installs a CPU-only build.
2. `python -m pip install open_clip_torch scikit-learn matplotlib pillow`
3. Check that PyTorch sees the card. This should print `True` and its name:
   `python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"`
4. From the folder that holds the scripts:
   `python cub_fewshot.py all --data data --out results`, then `python make_figures.py --out results` and
   `python report_analysis.py --out results`

`all` runs stages 1 to 5 below with default settings and can be stopped and restarted at any point. Plan for about
6 GB of disk (dataset, decoded-image cache, model weights). Images stay in main memory and move to the GPU one batch
at a time, so GPU memory use is modest: the largest stage is ResNet-50 at batch 32 with mixed precision. The runs
in `results/` were made on one RTX 3060. With a desktop CPU, `--workers 6` speeds up image decoding.

## Run order

Times for stages 3 to 5 are the ones recorded in `results/runs.jsonl` on an RTX 3060. Stages 1 and 2 were not timed.

| # | Command | GPU | Time on an RTX 3060 | Gives you |
|---|---|---|---|---|
| 1 | `python cub_fewshot.py prepare --data data --out results` | no | not timed | Dataset, `manifest.csv`, `splits.json` |
| 2 | `python cub_fewshot.py features --out results` | yes | not timed | Cached features for DINOv2, CLIP, ResNet-50 |
| 3 | `python cub_fewshot.py zeroshot --out results` then `probe --out results` | optional | about 10 min for the 54 probe runs, at most 31 s each | CLIP zero-shot and three probe curves |
| 4 | `python cub_fewshot.py finetune --model resnet50 --out results` | yes | about 22 min per seed, from 54 s at k = 1 to 9 min at k = all | ResNet-50 fine-tuning curve |
| 5 | `python cub_fewshot.py finetune --model smallcnn --out results` | yes | about 12 min per seed | From-scratch baseline curve |
| 6 | `python make_figures.py --out results` | no | seconds | `results/figures`, `results/tables` |
| 7 | `python report_analysis.py --out results` | no | seconds | The report's two result figures in `results/report_figures`, and every number quoted in the report printed to the terminal |

Stages 1 to 3 plus 6 already produce the main figure with three of its five series (CLIP zero-shot and the
two probe curves). Every stage records finished runs in `results/runs.jsonl` and skips them on a re-run, so an
interrupted session loses at most one run.
Add `--seeds 0` to any stage to do one seed first.

The first 11 ResNet-50 fine-tuning runs in `runs.jsonl` (seed 0 and five of seed 1) show times about ten times
longer. They were made with an earlier version of the script that used two slower GPU settings. The training recipe
was the same.

## Protocol

**Data.** Official CUB split: 5,994 training and 5,794 test images, 200 species, 29 or 30 training images per
species. The proposal's k = 50 does not exist in this split, so the sweep is k = 0 (CLIP only), 1, 2, 5, 10, 20, all.

**Shared subsets.** For each seed, `prepare` shuffles each species' training images once and stores the order in
`splits.json`. The k-shot set is the first k of that order, so sets are nested (the 5-shot set contains the 2-shot
set) and every method trains on exactly the same images.

**Methods.**

| Method | Pretraining | What is trained | Settings |
|---|---|---|---|
| Small CNN (1.7M parameters, 5 conv layers) | none | everything | SGD + Nesterov, lr 0.05, cosine schedule with 5% warm-up, weight decay 5e-4, label smoothing 0.1, dropout 0.2, batch 64, 60 epochs and at least 1,000 steps |
| ResNet-50 (23.9M) fine-tuned | ImageNet-1k, supervised (torchvision V1 weights) | everything | SGD + Nesterov, lr 0.001 backbone and 0.01 new head, cosine schedule with 5% warm-up, weight decay 1e-4, batch 32, 30 epochs and at least 500 steps |
| DINOv2 ViT-B/14 (86.6M) | LVD-142M, self-supervised | linear layer only | probe below, on the 768-d class token |
| CLIP ViT-B/16 (86.2M image tower) | 400M image-text pairs | linear layer only; nothing at k = 0 | probe below, on the 512-d image embedding |
| ResNet-50 frozen (control) | ImageNet-1k, supervised | linear layer only | probe below, on the 2,048-d pooled feature |

The last row is an addition to the proposal. The proposal compares a fine-tuned CNN with frozen transformers, which
changes the pretraining and the adaptation method at once. A frozen ResNet-50 probe isolates the two.

**Linear probe.** Features are L2-normalized. The classifier is multinomial logistic regression minimizing
mean cross-entropy + (λ/2)·‖W‖², solved to convergence with L-BFGS, so the result depends on λ and not on optimizer
settings. λ is chosen from {1, 1e-1, ..., 1e-7} by stratified cross-validation inside the k labeled images
(min(5, k) folds). At k = 1 nothing can be held out, so λ = 1 is used; at that strength the probe behaves like a
nearest-class-mean classifier.

**CLIP zero-shot.** Species names come from the CUB folder names with underscores replaced by spaces. The primary
prompt, "a photo of a {species}, a type of bird.", is the one in the CLIP repository [3] for Birdsnap and was fixed
in advance. Two other prompts, "a photo of a {species}." and the bare name, were run as a check and give 55.1% and
56.1%. They were not used to pick a winner.

**Images.** 224 x 224 everywhere. End-to-end training uses a random resized crop (35% to 100% of the area) and a
horizontal flip; evaluation uses a centre crop. Each frozen backbone uses its own published preprocessing.

**No test-set tuning.** Probes are tuned by cross-validation within the label budget. The two training recipes are
fixed in advance and identical for every k, the same idea as BiT's fixed fine-tuning rule [6].

**Metrics.** Top-1 accuracy, macro-F1, and recall averaged over the worst 10% of species (20 of 200). The third is
there because a near-balanced test set makes macro-F1 track accuracy closely; `prepare` prints the per-class counts.
Test predictions for every run are saved in `results/preds`, which is what the confusion figures use.

**Seeds.** Three. A seed changes which images are labeled, the cross-validation folds, and (for trained networks)
the initialization and augmentation. At k = all the labeled set is the same for every seed, so the spread there
reflects training noise only.

## Checks against published numbers

| Quantity | Published | This repository | Source |
|---|---|---|---|
| CLIP ViT-B/16 zero-shot on CUB | 56.35% | 55.3% | [4] |
| DINOv2 ViT-B/14 linear probe, all labels | 89.6% | 90.0% | [2], Table 8 (probe tuned differently) |
| ResNet-50 fine-tuned, all labels | 78.01% | 80.1% | [5], Table 2 |
| ResNet-50 fine-tuned, 50% / 30% / 15% of training data (about 15 / 9 / 4.5 per species) | 70.12% / 59.68% / 45.25% | 77.0% / 67.4% / 52.3% at 20 / 10 / 5 per species | [5], Table 2 |

The three direct comparisons are within about 2 points. The last row has no matching budget and is only for context.

This check found one bug. The first CLIP runs scored 48.9% zero-shot, because the OpenAI weights had been loaded into
a model definition with the wrong activation function, which the library reports only as a warning. `runs.jsonl`
still holds those 21 rows (3 zero-shot and 18 probe runs), so it has 114 rows for 93 runs. The scripts use the latest
row for each run.

## Figures and tables

| Output | Shows |
|---|---|
| `fig1_accuracy_vs_labels.png` | The main result: accuracy against labels per species for the four proposed methods |
| `fig2_frozen_vs_finetuned.png` | The control: all frozen probes, plus ResNet-50 fine-tuned |
| `fig3_worst_species.png` | Same axes as fig1 for the worst 10% of species |
| `fig4_clip_zero_shot_failures.png` | The 15 species CLIP misses most at zero labels, what it calls them, and their recall with a 5-label DINOv2 probe |
| `fig5_confusions.png` | Confusion matrix with correct predictions hidden; species are grouped by the last word of their name (Sparrow, Warbler, ...), which CUB's ordering keeps adjacent |
| `tables/results.md`, `results_long.csv` | Mean ± s.d. for every method, budget and metric |
| `tables/summary.md` | Labels needed to pass CLIP zero-shot and to match fine-tuned ResNet-50; share of errors within a family; top confused pairs |
| `report_figures/budget_curves.pdf`, `species_analysis.pdf` | The two result figures in the report. `report_analysis.py` writes them; they are not stored in the repository |

## Limits

- **The pretrained models have probably seen these birds.** The CUB page warns that its images overlap ImageNet [1].
  DINOv2's pretraining set was assembled by retrieving web images similar to several datasets, CUB's training split
  among them, with near-duplicates of benchmark test images removed [2]. An informal comparison found CLIP zero-shot about 10 points lower on newly collected CUB-style
  photos [9]. Results here are an optimistic bound for truly rare species.
- **CUB is a proxy.** Curated, centred photos of North American birds are not camera-trap frames.
- **One dataset, fixed training recipes, 224 px.**

## Possible extensions

None of these were run for the report.

- **Rare Species** [7]: 400 IUCN Red List species with 30 images each, almost the same size as CUB and a direct
  match for the motivation. Only stages 2 and 3 would need to run on it; it needs its own loader that writes
  `manifest.csv`, `classes.json` and `splits.json` in the same format.
- `--backbones bioclip` adds a biology-specific CLIP model [7]; `--backbones dinov2_vits14` adds a DINOv2 the
  size of ResNet-50; `probe --textinit` starts the CLIP probe from the zero-shot classifier.

## References

1. Wah et al., The Caltech-UCSD Birds-200-2011 Dataset. https://vision.caltech.edu/datasets/cub_200_2011
2. Oquab et al., DINOv2: Learning Robust Visual Features without Supervision. https://arxiv.org/pdf/2304.07193
3. Radford et al., Learning Transferable Visual Models From Natural Language Supervision. https://arxiv.org/pdf/2103.00020
4. Menon and Vondrick, Visual Classification via Description from Large Language Models. https://arxiv.org/pdf/2210.07183
5. You et al., Co-Tuning for Transfer Learning. https://ise.thss.tsinghua.edu.cn/~mlong/doc/co-tuning-for-transfer-learning-nips20.pdf
6. Kolesnikov et al., Big Transfer (BiT): General Visual Representation Learning. https://arxiv.org/pdf/1912.11370
7. Stevens et al., BioCLIP: A Vision Foundation Model for the Tree of Life. https://arxiv.org/pdf/2311.18803
8. Stevens, Rayeed and Kline, Mind the (Data) Gap: Evaluating Vision Systems in Small Data Applications. https://arxiv.org/pdf/2504.06486
9. Sun, Understanding Dataset Bias in CLIP (blog post, GWU). https://blogs.gwu.edu/pless/?p=1340
