"""Figures and statistics for the course report. Reads <out>/runs.jsonl and <out>/preds/.

Example:  python report_analysis.py --out ./results
Writes budget_curves.pdf and species_analysis.pdf to <out>/report_figures and prints the
numbers quoted in the report.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle

from make_figures import Results, group_of

BLUE, BLUE_LIGHT, ORANGE, AQUA, GRAY = "#2a78d6", "#86b6ef", "#eb6834", "#1baf7a", "#6b6a65"
INK, INK2, GRID, AXIS = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"

DINO, CLIP, RN_FT, RN_PROBE, CNN = (("probe", "dinov2_vitb14"), ("probe", "clip_vitb16"), ("finetune", "resnet50"),
                                    ("probe", "resnet50"), ("scratch", "smallcnn"))
# key, legend label, short name, colour, marker, filled
SERIES = [
    (DINO, "DINOv2, frozen + linear probe", "DINOv2 probe", BLUE, "o", True),
    (CLIP, "CLIP, frozen + linear probe", "CLIP probe", ORANGE, "s", True),
    (RN_FT, "ResNet-50, fine-tuned", "ResNet-50 fine-tuned", AQUA, "^", True),
    (RN_PROBE, "ResNet-50, frozen + linear probe", "ResNet-50 probe", AQUA, "^", False),
    (CNN, "Small CNN, from scratch", "CNN from scratch", GRAY, "D", True),
]
BUDGETS = ["1", "2", "5", "10", "20", "all"]
MIN_GROUP = 5


def use_report_style():
    installed = {f.name for f in font_manager.fontManager.ttflist}
    family = next((f for f in ("Liberation Sans", "Arial", "Helvetica") if f in installed), "DejaVu Sans")
    plt.rcParams.update({
        "font.family": family, "font.size": 7.5, "pdf.fonttype": 42, "text.color": INK,
        "axes.labelcolor": INK2, "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "xtick.color": AXIS, "ytick.color": AXIS,
        "xtick.labelcolor": INK2, "ytick.labelcolor": INK2, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    })


# ------------------------------------------------------------------------- statistics


def zero_shot_run(results, prompt="bird"):
    return next(r for r in results.select("zeroshot", "clip_vitb16") if r["prompt"] == prompt)


def recall_by_run(results, runs):
    """Per-species recall in percent, one row per run."""
    support = np.bincount(results.y_test, minlength=results.n_classes)
    rows = []
    for run in sorted(runs, key=lambda r: r["seed"]):
        pred = np.load(results.out / "preds" / f"{run['run_id']}.npy")
        rows.append(100 * np.bincount(results.y_test[pred == results.y_test], minlength=results.n_classes) / support)
    return np.array(rows)


def error_counts(results, runs):
    errors = results.confusion(runs)
    np.fill_diagonal(errors, 0)
    return errors


def same_group_matrix(results):
    groups = np.array([group_of(name) for name in results.class_names])
    return groups, groups[:, None] == groups[None, :]


def within_group_share(results, runs):
    _, same = same_group_matrix(results)
    errors = error_counts(results, runs)
    return 100 * errors[same].sum() / errors.sum()


def zero_shot_failures(results):
    """Species with 0% zero-shot recall: (name, DINOv2 5-label recall, most frequent zero-shot prediction and its share)."""
    run = zero_shot_run(results)
    recall = recall_by_run(results, [run])[0]
    pred = np.load(results.out / "preds" / f"{run['run_id']}.npy")
    probe = recall_by_run(results, results.select(*DINO, k="5")).mean(0)
    rows = []
    for c in np.flatnonzero(recall == 0):
        counts = np.bincount(pred[results.y_test == c], minlength=results.n_classes)
        top = int(counts.argmax())
        rows.append((results.class_names[c], float(probe[c]), results.class_names[top], 100 * counts[top] / counts.sum(),
                     int((pred == c).sum())))
    return recall, rows


def group_errors(results, runs):
    """Error rate per name group, split into errors inside and outside the group (percent of the group's test photos)."""
    groups, _ = same_group_matrix(results)
    confusion = results.confusion(runs)
    errors = confusion.copy()
    np.fill_diagonal(errors, 0)
    rows = []
    for group in sorted(set(groups)):
        members = np.flatnonzero(groups == group)
        if len(members) < MIN_GROUP:
            continue
        total = confusion[members].sum()
        inside = errors[np.ix_(members, members)].sum()
        rows.append((group, len(members), 100 * inside / total, 100 * (errors[members].sum() - inside) / total))
    return sorted(rows, key=lambda row: -(row[2] + row[3]))


def top_confusions(results, runs, n=5):
    confusion = results.confusion(runs)
    share = 100 * confusion / confusion.sum(1, keepdims=True)
    np.fill_diagonal(share, 0)
    order = np.dstack(np.unravel_index(np.argsort(-share, axis=None)[:n], share.shape))[0]
    return [(results.class_names[i], results.class_names[j], float(share[i, j])) for i, j in order]


# ---------------------------------------------------------------------------- figures


def marker_style(colour, marker, filled):
    size = {"o": 5.6, "s": 5.2, "^": 5.8, "D": 4.6}[marker]
    if filled:
        return dict(marker=marker, markersize=size, markerfacecolor=colour, markeredgecolor="white", markeredgewidth=0.8)
    return dict(marker=marker, markersize=size - 1.2, markerfacecolor="white", markeredgecolor=colour, markeredgewidth=1.2)


def budget_panel(ax, results, metric, title):
    x = np.arange(1, len(BUDGETS) + 1)
    for key, _, _, colour, marker, filled in SERIES:
        mean, sd = np.array([results.stats(key, k, metric)[:2] for k in BUDGETS]).T
        ax.fill_between(x, mean - sd, mean + sd, color=colour, alpha=0.15, linewidth=0, zorder=2)
        ax.plot(x, mean, color=colour, linewidth=1.5, solid_capstyle="round", solid_joinstyle="round",
                zorder=3 if filled else 4, clip_on=False, **marker_style(colour, marker, filled))
    ax.plot([0], [100 * zero_shot_run(results)[metric]], marker="*", markersize=9.5, color=ORANGE, markeredgecolor="white",
            markeredgewidth=0.7, linestyle="none", zorder=5, clip_on=False)
    ax.set_xlim(-0.35, len(BUDGETS) + 0.3)
    ax.set_ylim(-5, 100)
    ax.set_xticks(range(len(BUDGETS) + 1), ["0"] + BUDGETS)
    ax.set_yticks(range(0, 101, 20))
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=3)
    ax.spines["bottom"].set_visible(False)
    ax.set_title(title, loc="left", fontsize=8, color=INK, pad=5)
    ax.set_xlabel("Labeled training images per species")


def figure_budgets(results, path):
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.16), sharey=True)
    budget_panel(axes[0], results, "acc", "(a) Top-1 accuracy (%)")
    budget_panel(axes[1], results, "worst10_recall", "(b) Recall on the worst 10% of species (%)")
    axes[1].tick_params(labelleft=True)
    handles = [Line2D([], [], color=c, linewidth=1.5, **marker_style(c, m, f)) for _, _, _, c, m, f in SERIES]
    labels = [label for _, label, _, _, _, _ in SERIES]
    handles.insert(2, Line2D([], [], color=ORANGE, marker="*", markersize=9.5, linestyle="none",
                             markeredgecolor="white", markeredgewidth=0.7))
    labels.insert(2, "CLIP, zero-shot (no labels)")
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=7.5, handlelength=2.4,
               columnspacing=1.8, handletextpad=0.6, borderaxespad=0.1, labelcolor=INK2)
    fig.subplots_adjust(left=0.055, right=0.995, top=0.737, bottom=0.193, wspace=0.13)
    fig.savefig(path)
    plt.close(fig)


def rounded_bar(ax, y, start, end, height, colour, radius_pt=1.6):
    """Horizontal bar with a rounded right end and a square left end."""
    to_data = ax.transData.inverted()
    dx = (to_data.transform((radius_pt * ax.figure.dpi / 72, 0)) - to_data.transform((0, 0)))[0]
    dy = abs((to_data.transform((0, radius_pt * ax.figure.dpi / 72)) - to_data.transform((0, 0)))[1])
    if end - start <= 2 * dx:
        ax.add_patch(Rectangle((start, y - height / 2), end - start, height, color=colour, linewidth=0, zorder=3))
        return
    ax.add_patch(FancyBboxPatch((start, y - height / 2), end - start, height, linewidth=0, facecolor=colour, zorder=3,
                                boxstyle=f"round,pad=0,rounding_size={dx}", mutation_aspect=dy / dx))
    ax.add_patch(Rectangle((start, y - height / 2), (end - start) / 2, height, color=colour, linewidth=0, zorder=3))


def figure_species(results, path):
    fig = plt.figure(figsize=(5.5, 2.3))
    grid = fig.add_gridspec(1, 2, width_ratios=[1.0, 0.8], left=0.262, right=0.975, top=0.785, bottom=0.147, wspace=0.72)

    ax = fig.add_subplot(grid[0])
    _, failures = zero_shot_failures(results)
    items = sorted(((name, probe) for name, probe, _, _, _ in failures), key=lambda item: item[1])
    ys = np.arange(len(items))
    for y, (_, value) in zip(ys, items):
        ax.plot([0, value], [y, y], color=AXIS, linewidth=0.8, zorder=2, solid_capstyle="round")
    star = dict(marker="*", markersize=7.5, color=ORANGE, markeredgecolor="white", markeredgewidth=0.6, linestyle="none")
    dot = dict(marker="o", markersize=5.2, color=BLUE, markeredgecolor="white", markeredgewidth=0.8, linestyle="none")
    ax.plot([0] * len(items), ys, zorder=4, clip_on=False, **star)
    ax.plot([value for _, value in items], ys, zorder=4, clip_on=False, **dot)
    ax.set_yticks(ys, [name for name, _ in items])
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.7, len(items) - 0.3)
    ax.set_xticks(range(0, 101, 25))
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=3)
    ax.tick_params(axis="y", pad=7)
    ax.spines["bottom"].set_visible(False)
    ax.set_xlabel("Recall on the species' test photos (%)")
    fig.text(0.008, 0.965, "(a) Species with 0% recall under zero-shot CLIP", fontsize=8, color=INK, va="top")
    fig.legend([Line2D([], [], **star), Line2D([], [], **dot)], ["CLIP, zero-shot", "DINOv2 probe, 5 labels"],
               loc="upper left", bbox_to_anchor=(0.0, 0.905), ncol=2, frameon=False, fontsize=7.5, handletextpad=0.2,
               columnspacing=1.0, borderaxespad=0.2, labelcolor=INK2)

    ax = fig.add_subplot(grid[1])
    groups = group_errors(results, results.select(*DINO, k="5"))[::-1]
    ys = np.arange(len(groups))
    ax.set_xlim(0, 56)
    ax.set_ylim(-0.7, len(groups) - 0.3)
    height, gap = 0.56, 0.5
    for y, (_, _, inside, outside) in zip(ys, groups):
        if outside > 2 * gap:
            ax.add_patch(Rectangle((0, y - height / 2), inside - gap / 2, height, color=BLUE, linewidth=0, zorder=3))
            rounded_bar(ax, y, inside + gap / 2, inside + outside, height, BLUE_LIGHT)
        else:
            rounded_bar(ax, y, 0, inside, height, BLUE)
        ax.text(inside + outside + 1.2, y, f"{inside + outside:.0f}", va="center", ha="left", fontsize=7.5, color=INK2)
    ax.set_yticks(ys, [f"{name}s ({count})" for name, count, _, _ in groups])
    ax.set_xticks(range(0, 51, 10))
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=3)
    ax.tick_params(axis="y", pad=4)
    ax.spines["bottom"].set_visible(False)
    ax.axvline(0, color=AXIS, linewidth=0.8, zorder=4)
    ax.set_xlabel("Test photos misclassified (%)")
    left = ax.get_position().x0 - 0.185
    fig.text(left, 0.965, "(b) DINOv2 probe errors by name group", fontsize=8, color=INK, va="top")
    fig.legend([Patch(color=BLUE), Patch(color=BLUE_LIGHT)], ["within the group", "outside the group"], loc="upper left",
               bbox_to_anchor=(left - 0.008, 0.905), ncol=2, frameon=False, fontsize=7.5, handlelength=1.0, handleheight=0.7,
               handletextpad=0.4, columnspacing=1.0, borderaxespad=0.2, labelcolor=INK2)
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------------------- summary


def print_summary(results):
    acc = {key: {k: results.stats(key, k, "acc") for k in BUDGETS} for key, *_ in SERIES}
    zs = {r["prompt"]: 100 * r["acc"] for r in results.select("zeroshot", "clip_vitb16")}

    print(f"\n{len(results.runs)} runs, {len(results.y_test)} test images, {results.n_classes} species")
    print("\nTop-1 accuracy (%), mean +- sd over seeds")
    print(f"{'':<22}" + "".join(f"{k:>12}" for k in BUDGETS))
    for key, _, short, *_ in SERIES:
        print(f"{short:<22}" + "".join(f"{acc[key][k][0]:>7.1f} +-{acc[key][k][1]:>3.1f}" for k in BUDGETS))
    print("\nWorst-10% recall (%), mean over seeds")
    for key, _, short, *_ in SERIES:
        print(f"{short:<22}" + "".join(f"{results.stats(key, k, 'worst10_recall')[0]:>12.1f}" for k in BUDGETS))
    print("\nZero-shot CLIP by prompt: " + ", ".join(f"{name} {value:.1f}" for name, value in zs.items())
          + f"   worst-10% recall {100 * zero_shot_run(results)['worst10_recall']:.1f}")

    gap = lambda a, b, k: acc[a][k][0] - acc[b][k][0]
    print("\nGaps in top-1 accuracy (points)")
    print(f"  DINOv2 probe (5 labels) - ResNet-50 fine-tuned (all): {acc[DINO]['5'][0] - acc[RN_FT]['all'][0]:.1f}")
    print(f"  DINOv2 probe, all - 5 labels: {acc[DINO]['all'][0] - acc[DINO]['5'][0]:.1f}")
    for label, a, b in (("DINOv2 probe - CLIP probe", DINO, CLIP), ("ResNet-50 probe - fine-tuned", RN_PROBE, RN_FT),
                        ("DINOv2 probe - ResNet-50 probe", DINO, RN_PROBE), ("CLIP probe - ResNet-50 fine-tuned", CLIP, RN_FT)):
        print(f"  {label}: " + "  ".join(f"{k}: {gap(a, b, k):+.1f}" for k in BUDGETS))
    print("  CLIP probe - zero-shot: " + "  ".join(f"{k}: {acc[CLIP][k][0] - zs['bird']:+.1f}" for k in BUDGETS))
    worst_f1_gap = max(abs(results.stats(key, k, "acc")[0] - results.stats(key, k, "macro_f1")[0]) for key, *_ in SERIES for k in BUDGETS)
    print(f"  largest |macro-F1 - accuracy| over trained settings: {worst_f1_gap:.1f}")
    print(f"  standard error of an accuracy of 80% on this test set: {100 * (0.8 * 0.2 / len(results.y_test)) ** 0.5:.2f}")

    print("\nSpread of per-species recall across seeds, DINOv2 probe (max - min, points)")
    for k in ("1", "2", "5", "10", "20"):
        recall = recall_by_run(results, results.select(*DINO, k=k))
        spread = recall.max(0) - recall.min(0)
        print(f"  {k:>2} per species: mean {spread.mean():.1f}, species with a spread of 50 or more: {(spread >= 50).sum()}")

    recall, failures = zero_shot_failures(results)
    print(f"\nZero-shot CLIP: {(recall >= 90).sum()} species with recall >= 90%, {(recall < 10).sum()} below 10%, {len(failures)} at 0%")
    print(f"  {'species at 0%':<26}{'DINOv2 probe, 5 labels':>24}   most frequent zero-shot prediction     times its name is predicted")
    for name, probe, top, share, predicted in sorted(failures, key=lambda row: -row[1]):
        print(f"  {name:<26}{probe:>24.1f}   {top + f' ({share:.0f}%)':<38}{predicted:>6}")

    probe5 = results.select(*DINO, k="5")
    groups, same = same_group_matrix(results)
    sizes = np.array([(groups == g).sum() for g in groups])
    print(f"\nShare of errors inside the same name group (%). Even spread over the other species would give "
          f"{100 * np.mean((sizes - 1) / (results.n_classes - 1)):.1f}")
    for key, _, short, *_ in SERIES:
        print(f"  {short:<22}" + "".join(f"{within_group_share(results, results.select(*key, k=k)):>8.1f}" for k in BUDGETS))
    print(f"  {'CLIP zero-shot':<22}{within_group_share(results, [zero_shot_run(results)]):>8.1f}")
    print(f"\nDINOv2 probe, 5 labels: error rate by name group with at least {MIN_GROUP} species (% of test photos)")
    for name, count, inside, outside in group_errors(results, probe5):
        print(f"  {name + 's':<14}{count:>3} species   total {inside + outside:5.1f}   inside the group {inside:5.1f}   outside {outside:5.1f}")
    print("\nDINOv2 probe, 5 labels: most frequent confusions (% of the true species' test photos)")
    for true, predicted, share in top_confusions(results, probe5):
        print(f"  {true} -> {predicted}: {share:.1f}")

    print("\nSeconds per run")
    for key, _, short, *_ in SERIES:
        seconds = [r["seconds"] for r in results.select(*key) if key[0] == "probe" or r.get("execution")]
        print(f"  {short:<22} {min(seconds):6.1f} to {max(seconds):6.1f}   ({len(seconds)} runs"
              + ("" if key[0] == "probe" else " with the final execution settings") + ")")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="results", help="results folder written by cub_fewshot.py")
    parser.add_argument("--figures", default=None, help="folder for the PDF figures; default <out>/report_figures")
    args = parser.parse_args()

    results = Results(args.out)
    use_report_style()
    figure_dir = Path(args.figures) if args.figures else Path(args.out) / "report_figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    figure_budgets(results, figure_dir / "budget_curves.pdf")
    figure_species(results, figure_dir / "species_analysis.pdf")
    print(f"wrote budget_curves.pdf and species_analysis.pdf to {figure_dir}")
    print_summary(results)


if __name__ == "__main__":
    main()
