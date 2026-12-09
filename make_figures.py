"""Figures and tables for the label-budget study. Reads <out>/runs.jsonl and <out>/preds/.

Example:  python make_figures.py --out ./results
Writes PNGs to <out>/figures and CSV / Markdown tables to <out>/tables.
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

from cub_fewshot import loader_version

INK, INK_SECONDARY, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#ffffff"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
BLUE_RAMP = ["#ffffff", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]

# Colour follows the model family and never changes between figures; the marker is the second cue.
# (method, model): (legend label, short label, colour, marker, filled)
SERIES = {
    ("probe", "dinov2_vitb14"): ("DINOv2 ViT-B/14, frozen + linear probe", "DINOv2 probe", BLUE, "o", True),
    ("probe", "clip_vitb16"): ("CLIP ViT-B/16, frozen + linear probe", "CLIP probe", ORANGE, "s", True),
    ("finetune", "resnet50"): ("ResNet-50 (ImageNet), fine-tuned", "ResNet-50 fine-tuned", AQUA, "^", True),
    ("scratch", "smallcnn"): ("Small CNN, trained from scratch", "CNN from scratch", MUTED, "D", True),
    ("probe", "resnet50"): ("ResNet-50 (ImageNet), frozen + linear probe", "ResNet-50 probe", AQUA, "^", False),
    ("probe_textinit", "clip_vitb16"): ("CLIP ViT-B/16, probe started from zero-shot", "CLIP probe (text init)", ORANGE, "s", False),
    ("probe", "dinov2_vits14"): ("DINOv2 ViT-S/14, frozen + linear probe", "DINOv2-S probe", BLUE, "o", False),
    ("probe", "dinov2_vitl14"): ("DINOv2 ViT-L/14, frozen + linear probe", "DINOv2-L probe", BLUE, "P", False),
    ("probe", "bioclip"): ("BioCLIP, frozen + linear probe", "BioCLIP probe", ORANGE, "X", False),
}
MAIN = [("probe", "dinov2_vitb14"), ("probe", "clip_vitb16"), ("finetune", "resnet50"), ("scratch", "smallcnn")]
CONTROL = [("probe", "dinov2_vitb14"), ("probe", "clip_vitb16"), ("probe", "resnet50"), ("finetune", "resnet50")]
ZERO_SHOT = ("clip_vitb16", "bird")
METRICS = {"acc": "Top-1 accuracy (%)", "macro_f1": "Macro-F1 (%)", "worst10_recall": "Recall on the worst 10% of species (%)"}

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 10, "text.color": INK, "axes.labelcolor": INK_SECONDARY,
    "axes.edgecolor": AXIS, "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK_SECONDARY,
    "ytick.labelcolor": INK_SECONDARY, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
})


# ------------------------------------------------------------------------------ data


class Results:
    def __init__(self, out):
        self.out = Path(out)
        latest = {}
        for line in (self.out / "runs.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                run = json.loads(line)
                latest[run["run_id"]] = run
        self.runs = [r for r in latest.values() if r.get("loader", 1) == loader_version(r["model"])]
        if len(self.runs) < len(latest):
            print(f"Leaving out {len(latest) - len(self.runs)} run(s) made before a fix to how their backbone is "
                  "loaded. Run cub_fewshot.py again to redo them.")
        self.class_names = json.loads((self.out / "classes.json").read_text(encoding="utf-8"))
        with open(self.out / "manifest.csv", newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.y_test = np.array([int(r["label"]) for r in rows if r["is_train"] == "0"])
        self.n_classes = len(self.class_names)
        self.test_run = any(r.get("test_run") for r in self.runs)

    def select(self, method, model, k=None):
        return [r for r in self.runs if r["method"] == method and r["model"] == model and (k is None or r["k"] == str(k))]

    def budgets(self, keys):
        ks = {r["k"] for key in keys for r in self.select(*key)}
        return sorted((k for k in ks if k != "all"), key=int) + (["all"] if "all" in ks else [])

    def stats(self, key, k, metric):
        values = [100 * r[metric] for r in self.select(*key, k=k)]
        if not values:
            return None
        return float(np.mean(values)), float(np.std(values, ddof=1)) if len(values) > 1 else 0.0, len(values)

    def zero_shot(self, metric="acc", prompt=None):
        model, default_prompt = ZERO_SHOT
        runs = [r for r in self.select("zeroshot", model) if r["prompt"] == (prompt or default_prompt)]
        return 100 * runs[0][metric] if runs else None

    def all_label_count(self):
        counts = [r["labels_per_class"] for r in self.runs if r["k"] == "all"]
        return round(float(np.mean(counts))) if counts else None

    def recall_per_class(self, runs):
        """Per-species recall, averaged over the given runs (typically the seeds of one setting)."""
        recalls = []
        for r in runs:
            pred = np.load(self.out / "preds" / f"{r['run_id']}.npy")
            hits = np.bincount(self.y_test[pred == self.y_test], minlength=self.n_classes)
            recalls.append(hits / np.maximum(1, np.bincount(self.y_test, minlength=self.n_classes)))
        return np.mean(recalls, axis=0)

    def confusion(self, runs):
        matrix = np.zeros((self.n_classes, self.n_classes))
        for r in runs:
            pred = np.load(self.out / "preds" / f"{r['run_id']}.npy")
            np.add.at(matrix, (self.y_test, pred), 1)
        return matrix


def budget_label(k, all_count):
    return f"all (≈{all_count})" if k == "all" else str(k)


def subtitle(results, text):
    return "TEST RUN WITH RANDOM WEIGHTS: NOT REAL RESULTS" if results.test_run else text


def finish(fig, path):
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"wrote {path}")


# --------------------------------------------------------------------------- figures


def spread_labels(ys, gap):
    """Move label positions apart until neighbours are at least `gap` apart, keeping their order."""
    order = np.argsort(ys)
    placed = np.array(ys, dtype=float)[order]
    for _ in range(100):
        moved = False
        for i in range(1, len(placed)):
            overlap = gap - (placed[i] - placed[i - 1])
            if overlap > 1e-9:
                placed[i - 1] -= overlap / 2
                placed[i] += overlap / 2
                moved = True
        if not moved:
            break
    result = np.empty(len(ys))
    result[order] = placed
    return result


def plot_budget_curves(results, keys, metric, title, note, path, zero_shot=True):
    keys = [k for k in keys if results.select(*k)]
    if not keys:
        print(f"skipped {path.name}: none of its series have runs yet")
        return
    budgets = results.budgets(keys)
    position = {k: i + 1 for i, k in enumerate(budgets)}
    all_count = results.all_label_count()

    zs = results.zero_shot(metric) if zero_shot else None
    legend_rows = (len(keys) + (zs is not None) + 1) // 2
    fig, ax = plt.subplots(figsize=(9.6, 5.9))
    fig.subplots_adjust(left=0.075, right=0.74, top=0.86 - 0.045 * legend_rows, bottom=0.11)
    ax.set_ylim(0, 100)
    ax.set_xlim(-0.35 if zs is not None else 0.6, len(budgets) + 0.25)
    ax.yaxis.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)

    ends = []
    for key in keys:
        legend, short, color, marker, filled = SERIES[key]
        points = [(position[k], *results.stats(key, k, metric)[:2]) for k in budgets if results.stats(key, k, metric)]
        xs, means, stds = (np.array(v) for v in zip(*points))
        ax.fill_between(xs, np.clip(means - stds, 0, 100), np.clip(means + stds, 0, 100), color=color, alpha=0.12,
                        linewidth=0)
        ax.plot(xs, means, color=color, linewidth=2, marker=marker, markersize=8.5, markeredgewidth=1.6,
                markerfacecolor=color if filled else SURFACE, markeredgecolor=SURFACE if filled else color,
                solid_capstyle="round", solid_joinstyle="round", label=legend, zorder=3, clip_on=False)
        ends.append((xs[-1], means[-1], short, color, marker, filled))

    if zs is not None:
        ax.axhline(zs, color=ORANGE, linewidth=1, alpha=0.45, zorder=1)
        ax.plot([0], [zs], color=ORANGE, marker="*", markersize=15, markeredgecolor=SURFACE, markeredgewidth=1.2,
                linestyle="none", label="CLIP ViT-B/16, zero-shot (species names only)", zorder=4)
        ends.append((len(budgets), zs, "CLIP zero-shot", ORANGE, "*", True))

    label_x = len(budgets) + 0.42
    for (x, y, short, color, marker, filled), label_y in zip(ends, spread_labels([e[1] for e in ends], gap=5.2)):
        ax.plot([x + 0.12, label_x - 0.08], [y, label_y], color=AXIS, linewidth=0.8, clip_on=False, zorder=1)
        ax.plot([label_x + 0.05], [label_y], marker=marker, markersize=9 if marker == "*" else 6.5, color=color,
                markerfacecolor=color if filled else SURFACE, markeredgewidth=1.3, clip_on=False, zorder=5)
        ax.text(label_x + 0.2, label_y, f"{short}  {y:.1f}", va="center", ha="left", fontsize=9.5, color=INK)

    ticks = ([0] if zs is not None else []) + [position[k] for k in budgets]
    ax.set_xticks(ticks)
    ax.set_xticklabels((["0"] if zs is not None else []) + [budget_label(k, all_count) for k in budgets])
    ax.set_xlabel("Labeled training images per species")
    ax.set_ylabel(METRICS[metric])
    fig.text(0.075, 0.965, title, fontsize=14, fontweight="bold", color=INK, va="top")
    fig.text(0.075, 0.915, subtitle(results, note), fontsize=9.5, color=INK_SECONDARY, va="top")
    ax.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.02), ncol=2, frameon=False, fontsize=8.5,
              labelcolor=INK_SECONDARY, handlelength=2.2, columnspacing=2.0, borderaxespad=0)
    finish(fig, path)


def plot_zero_shot_failures(results, compare_key, compare_k, path, n_rows=15):
    model, prompt = ZERO_SHOT
    zs_runs = [r for r in results.select("zeroshot", model) if r["prompt"] == prompt]
    compare_runs = results.select(*compare_key, k=compare_k)
    if not zs_runs or not compare_runs:
        print(f"skipped {path.name}: needs CLIP zero-shot and {SERIES[compare_key][1]} at k={compare_k}")
        return
    zs_recall = 100 * results.recall_per_class(zs_runs)
    cmp_recall = 100 * results.recall_per_class(compare_runs)
    confusion = results.confusion(zs_runs)
    np.fill_diagonal(confusion, 0)
    worst = sorted(range(results.n_classes), key=lambda c: (zs_recall[c], results.class_names[c]))[:n_rows]

    fig, ax = plt.subplots(figsize=(9.6, 0.34 * len(worst) + 1.9))
    fig.subplots_adjust(left=0.27, right=0.66, top=1 - 1.25 / fig.get_figheight(), bottom=0.55 / fig.get_figheight())
    rows = np.arange(len(worst))[::-1]
    ax.set_xlim(-3, 103)
    ax.set_ylim(-0.7, len(worst) - 0.3)
    ax.xaxis.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for row, c in zip(rows, worst):
        ax.plot([zs_recall[c], cmp_recall[c]], [row, row], color=AXIS, linewidth=2, zorder=1, solid_capstyle="round")
        confused_with = results.class_names[int(confusion[c].argmax())] if confusion[c].sum() else "(no errors)"
        ax.text(1.03, row, f"read as {confused_with}", transform=ax.get_yaxis_transform(), va="center", fontsize=8.5,
                color=INK_SECONDARY)
    ax.scatter(zs_recall[worst], rows, s=95, marker="s", color=ORANGE, edgecolor=SURFACE, linewidth=1.6, zorder=3,
               label="CLIP zero-shot (0 labels)")
    ax.scatter(cmp_recall[worst], rows, s=95, marker="o", color=BLUE, edgecolor=SURFACE, linewidth=1.6, zorder=3,
               label=f"{SERIES[compare_key][1]} ({compare_k} labels per species)")
    ax.set_yticks(rows)
    ax.set_yticklabels([results.class_names[c] for c in worst], fontsize=9, color=INK)
    ax.set_xlabel("Recall on that species' test images (%)")
    top = 1 - 0.18 / fig.get_figheight()
    fig.text(0.02, top, "The species CLIP misses with zero labels", fontsize=14, fontweight="bold", va="top")
    fig.text(0.02, top - 0.36 / fig.get_figheight(),
             subtitle(results, f"{len(worst)} lowest zero-shot recalls of {results.n_classes} species, "
                               "and the species each is most often mistaken for"),
             fontsize=9.5, color=INK_SECONDARY, va="top")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=8.5, labelcolor=INK_SECONDARY,
              handletextpad=0.3, columnspacing=1.5, borderaxespad=0.2)
    finish(fig, path)


def group_of(name):
    return name.split()[-1]


def plot_confusion(results, key, k, path):
    runs = results.select(*key, k=k)
    if not runs:
        print(f"skipped {path.name}: no runs for {SERIES[key][1]} at k={k}")
        return None
    confusion = results.confusion(runs)
    share = 100 * confusion / np.maximum(1, confusion.sum(1, keepdims=True))
    off_diagonal = share.copy()
    np.fill_diagonal(off_diagonal, 0)

    groups = [group_of(n) for n in results.class_names]
    blocks, start = [], 0
    for i in range(1, len(groups) + 1):
        if i == len(groups) or groups[i] != groups[start]:
            blocks.append((groups[start], start, i))
            start = i
    labelled = [b for b in blocks if b[2] - b[1] >= max(4, results.n_classes // 40)] or blocks

    fig, ax = plt.subplots(figsize=(7.6, 6.9))
    fig.subplots_adjust(left=0.17, right=0.90, top=0.885, bottom=0.055)
    cmap = LinearSegmentedColormap.from_list("blue_ramp", BLUE_RAMP)
    vmax = max(5.0, float(np.percentile(off_diagonal[off_diagonal > 0], 99))) if (off_diagonal > 0).any() else 5.0
    image = ax.imshow(off_diagonal, cmap=cmap, vmin=0, vmax=vmax, interpolation="nearest")
    for name, lo, hi in labelled:
        ax.add_patch(Rectangle((lo - 0.5, lo - 0.5), hi - lo, hi - lo, fill=False, edgecolor=MUTED, linewidth=0.8))
    ax.set_yticks([(lo + hi - 1) / 2 for _, lo, hi in labelled])
    ax.set_yticklabels([f"{name} ({hi - lo})" for name, lo, hi in labelled], fontsize=8.5, color=INK)
    ax.set_xticks([])
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(AXIS)
    ax.set_xlabel("Predicted species (same order)")
    ax.set_ylabel("True species, grouped by family name (species count)", labelpad=6)
    bar = fig.colorbar(image, ax=ax, fraction=0.035, pad=0.03)
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, labelsize=8.5)
    bar.set_label("Share of the true species' test images (%), correct predictions hidden", fontsize=8.5)
    fig.text(0.03, 0.975, "Which species get confused with each other", fontsize=14, fontweight="bold", va="top")
    fig.text(0.03, 0.932, subtitle(results, f"{SERIES[key][0]}, {budget_label(str(k), results.all_label_count())} "
                                            f"labels per species, errors pooled over {len(runs)} seed(s)"),
             fontsize=9.5, color=INK_SECONDARY, va="top")
    finish(fig, path)
    return confusion


# ---------------------------------------------------------------------------- tables


def write_tables(results, table_dir):
    keys = [key for key in SERIES if results.select(*key)]
    budgets = results.budgets(keys)
    all_count = results.all_label_count()

    with open(table_dir / "results_long.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "model", "labels_per_species", "seeds", "acc_mean", "acc_std", "macro_f1_mean",
                         "macro_f1_std", "worst10_recall_mean", "worst10_recall_std"])
        for r in results.select("zeroshot", ZERO_SHOT[0]):
            writer.writerow([f"zeroshot ({r['prompt']} prompt)", r["model"], 0, 1, f"{100 * r['acc']:.2f}", "",
                             f"{100 * r['macro_f1']:.2f}", "", f"{100 * r['worst10_recall']:.2f}", ""])
        for key in keys:
            for k in budgets:
                if results.stats(key, k, "acc"):
                    cells = [f"{v:.2f}" for m in METRICS for v in results.stats(key, k, m)[:2]]
                    writer.writerow([key[0], key[1], k, results.stats(key, k, "acc")[2], *cells])

    lines = []
    for metric, name in METRICS.items():
        lines += [f"**{name}**, mean ± s.d. over seeds", "",
                  "| Method | " + " | ".join(budget_label(k, all_count) for k in budgets) + " |",
                  "|---|" + "---:|" * len(budgets)]
        for key in keys:
            cells = []
            for k in budgets:
                s = results.stats(key, k, metric)
                cells.append(f"{s[0]:.1f} ± {s[1]:.1f}" if s else "")
            lines.append(f"| {SERIES[key][0]} | " + " | ".join(cells) + " |")
        lines.append("")
    (table_dir / "results.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {table_dir / 'results_long.csv'} and {table_dir / 'results.md'}")


def first_budget_reaching(results, key, target):
    for k in results.budgets([key]):
        s = results.stats(key, k, "acc")
        if s and s[0] >= target:
            return f"{budget_label(k, results.all_label_count())} labels per species"
    return "no tested budget"


def write_summary(results, table_dir, confusion, confusion_label):
    lines = ["# Headline numbers", ""]
    if results.test_run:
        lines += ["**TEST RUN WITH RANDOM WEIGHTS: these numbers are not results.**", ""]

    zs = results.zero_shot()
    if zs is not None:
        prompts = {r["prompt"]: 100 * r["acc"] for r in results.select("zeroshot", ZERO_SHOT[0])}
        lines += ["## Zero labels", "",
                  f"- CLIP zero-shot accuracy: {zs:.1f}% with the primary prompt; by prompt: "
                  + ", ".join(f"{p} {a:.1f}%" for p, a in prompts.items()) + ".", ""]

    reference = results.stats(("finetune", "resnet50"), "all", "acc")
    lines += ["## How few labels are enough", ""]
    for key in [k for k in SERIES if results.select(*k)]:
        parts = []
        if zs is not None:
            parts.append(f"passes CLIP zero-shot ({zs:.1f}%) at {first_budget_reaching(results, key, zs)}")
        if reference and key != ("finetune", "resnet50"):
            parts.append(f"matches fine-tuned ResNet-50 on all labels ({reference[0]:.1f}%) at "
                         f"{first_budget_reaching(results, key, reference[0])}")
        own = results.stats(key, "all", "acc")
        if own:
            parts.append(f"reaches 90% of its own all-label accuracy ({own[0]:.1f}%) at "
                         f"{first_budget_reaching(results, key, 0.9 * own[0])}")
        if parts:
            lines.append(f"- **{SERIES[key][1]}**: " + "; ".join(parts) + ".")
    lines.append("")

    if confusion is not None:
        errors = confusion.copy()
        np.fill_diagonal(errors, 0)
        groups = np.array([group_of(n) for n in results.class_names])
        same_group = groups[:, None] == groups[None, :]
        within = errors[same_group].sum() / max(1, errors.sum())
        sizes = np.array([(groups == g).sum() for g in groups])
        chance = float(np.mean((sizes - 1) / (results.n_classes - 1)))
        lines += [f"## Confusions ({confusion_label})", "",
                  f"- {100 * within:.0f}% of errors stay inside the true species' family name group "
                  f"(e.g. sparrow for sparrow); errors spread evenly over all other species would give {100 * chance:.0f}%.",
                  "", "| True species | Predicted as | Share of its test images |", "|---|---|---:|"]
        share = errors / np.maximum(1, confusion.sum(1, keepdims=True))
        for flat in np.argsort(share, axis=None)[::-1][:12]:
            t, p = divmod(int(flat), results.n_classes)
            if share[t, p] > 0:
                lines.append(f"| {results.class_names[t]} | {results.class_names[p]} | {100 * share[t, p]:.0f}% |")
        lines.append("")
    (table_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {table_dir / 'summary.md'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="results")
    parser.add_argument("--compare-k", default="5", help="label budget used for the per-species figures")
    args = parser.parse_args()

    results = Results(args.out)
    if results.test_run:
        print("WARNING: some runs used --random-weights. Figures are labelled as a test run.")
    figure_dir, table_dir = results.out / "figures", results.out / "tables"
    figure_dir.mkdir(exist_ok=True)
    table_dir.mkdir(exist_ok=True)
    seeds = len({r["seed"] for r in results.runs if r["method"] != "zeroshot"})
    note = f"{len(results.y_test):,} test images, {results.n_classes} species; line = mean, band = ± 1 s.d. over {seeds} seed(s)"

    plot_budget_curves(results, MAIN, "acc", "How accuracy grows with labels per species", note,
                       figure_dir / "fig1_accuracy_vs_labels.png")
    plot_budget_curves(results, CONTROL, "acc", "Frozen features against fine-tuning, same label budgets", note,
                       figure_dir / "fig2_frozen_vs_finetuned.png", zero_shot=False)
    plot_budget_curves(results, MAIN, "worst10_recall", "Recall on the worst 10% of species", note,
                       figure_dir / "fig3_worst_species.png")
    probes = [key for key in SERIES if key[0].startswith("probe") and results.select(*key)]
    if any(key not in MAIN + CONTROL for key in probes):
        plot_budget_curves(results, probes, "acc", "All frozen-feature probes", note,
                           figure_dir / "fig6_all_probes.png")
    probe = next((key for key in SERIES if key[0] == "probe" and results.select(*key, k=args.compare_k)),
                 ("probe", "dinov2_vitb14"))
    plot_zero_shot_failures(results, probe, args.compare_k, figure_dir / "fig4_clip_zero_shot_failures.png")
    confusion = plot_confusion(results, probe, args.compare_k, figure_dir / "fig5_confusions.png")
    write_tables(results, table_dir)
    write_summary(results, table_dir, confusion, f"{SERIES[probe][1]}, {args.compare_k} labels per species")


if __name__ == "__main__":
    main()
