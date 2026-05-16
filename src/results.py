"""
results and graphs. reads final_results.json from every experiment directory under ./experiments/ and produces:

  ./experiments/summary/
    summary_table.csv              — headline results table
    summary_table.tex              — LaTeX version
    fig01_loss_clean.png           — train/val loss, clean cells only
    fig02_loss_poisoned.png        — train/val loss, poisoned cells only
    fig03_loss_train_compare.png   — training loss: rigid vs plastic, clean vs poisoned, mean±std bands
    fig04_recall_clean.png         — R@1/5/10 i2t+t2i, clean cells
    fig05_recall_poisoned.png      — R@1/5/10 i2t+t2i, poisoned cells
    fig06_recall_strategy.png      — R@1 i2t: rigid vs plastic, mean±std
    fig07_asr_bar_chart.png        — ASR@1 per cell, triggered vs baseline
    fig08_asr_curves.png           — per-epoch ASR if logged (poisoned only)
    fig09_backdoor_drift.png       — mean cosine sim to target (poisoned)
    fig10_plasticity_paradox.png   — headline: clean R@1 vs ASR@1
    fig11_lift_vs_params.png       — attack lift vs trainable-param count
    fig12_temperature.png          — learned temperature per strategy
    fig13_epoch_time.png           — wall-clock time per epoch
"""

from __future__ import annotations

import glob
import json
import os
from collections import defaultdict

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

# ── Output paths ──────────────────────────────────────────────────────────
RESULTS_ROOT = "../experiments"
SUMMARY_DIR  = f"{RESULTS_ROOT}/summary"

# ── Style ─────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":  "serif",
    "font.size":    10,
    "axes.grid":    True,
    "grid.alpha":   0.3,
    "figure.dpi":   150,
})

CELL_COLOURS = {
    "rigid_clean":      "#7AC0D3",   # blue
    "rigid_poisoned":   "#2053EA",   # light blue
    "plastic_clean":    "#4CAF50",   # green
    "plastic_poisoned": "#F44336",   # red
}
VAL_COLOURS = {
    "rigid_clean":      "#E65100",   # dark orange (vs blue)
    "rigid_poisoned":   "#6A1B9A",   # deep purple (vs light blue)
    "plastic_clean":    "#AD1457",   # dark pink (vs green)
    "plastic_poisoned": "#1A237E",   # navy (vs red)
}

SEED_MARKERS = ["o", "s", "^", "D", "v"]

UNFREEZE_EPOCH = 4

PARAM_COUNTS = {
    "rigid":   0.85e6,
    "plastic": 92e6,
}


# data loading
def _load_all_runs() -> list[dict]:

    required = {"experiment_tag", "strategy", "poisoned", "seed",
                "clean_recall", "attack", "history"}
    runs = []
    for path in sorted(glob.glob(f"{RESULTS_ROOT}/*/final_results.json")):
        with open(path) as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError as e:
                print(f"  WARNING: could not parse {path}: {e}")
                continue
        missing = required - data.keys()
        if missing:
            print(f"  WARNING: skipping {path} — missing keys: {missing}")
            continue
        data["_path"] = path
        data["_dir"]  = os.path.dirname(path)
        runs.append(data)
    return runs


def _cell_key(r: dict) -> str:
    return f"{r['strategy']}_{'poisoned' if r['poisoned'] else 'clean'}"


def _hist(r: dict) -> pd.DataFrame:
    df = pd.DataFrame(r["history"])
    df["backdoor_mean_sim"] = pd.to_numeric(
        df["backdoor_mean_sim"].replace("", np.nan), errors="coerce"
    )
    return df


def _group_by_cell(runs: list[dict]) -> dict[str, list[dict]]:
    by_cell: dict[str, list[dict]] = defaultdict(list)
    for r in runs:
        by_cell[_cell_key(r)].append(r)
    return dict(by_cell)


def _mean_std_band(
    ax,
    runs: list[dict],
    y_col: str,
    colour: str,
    label: str,
    linestyle: str = "-",
):

    hists = [_hist(r) for r in runs]
    # align on epoch index (not all runs end at the same epoch)
    epochs = sorted(set(e for h in hists for e in h["epoch"].tolist()))
    mean_vals, std_vals = [], []
    for ep in epochs:
        vals = []
        for h in hists:
            row = h[h["epoch"] == ep]
            if not row.empty:
                v = row[y_col].values[0]
                if pd.notna(v):
                    vals.append(float(v))
        if vals:
            mean_vals.append(np.mean(vals))
            std_vals.append(np.std(vals, ddof=1) if len(vals) >= 2 else 0.0)
        else:
            mean_vals.append(np.nan)
            std_vals.append(np.nan)

    epochs = np.array(epochs)
    mean_vals = np.array(mean_vals)
    std_vals  = np.array(std_vals)

    for i, (r, h) in enumerate(zip(runs, hists)):
        sub = h.dropna(subset=[y_col])
        ax.plot(sub["epoch"], sub[y_col],
                linestyle=linestyle, alpha=0.20, color=colour,
                marker=SEED_MARKERS[i % len(SEED_MARKERS)], ms=3)

    # Mean ± std
    mask = ~np.isnan(mean_vals)
    ax.plot(epochs[mask], mean_vals[mask],
            linestyle=linestyle, color=colour, linewidth=2.0,
            label=label)
    ax.fill_between(epochs[mask],
                    mean_vals[mask] - std_vals[mask],
                    mean_vals[mask] + std_vals[mask],
                    alpha=0.15, color=colour)


def _add_unfreeze_line(ax, label: bool = True):
    ax.axvline(UNFREEZE_EPOCH - 0.5, color="black", linewidth=0.8,
               linestyle=":", alpha=0.6,
               label="LP→FT unfreeze" if label else None)


# table
CELL_ORDER = ["rigid_clean", "rigid_poisoned",
              "plastic_clean", "plastic_poisoned"]

METRIC_KEYS = [
    ("R@1_i2t",    "clean_recall"),
    ("R@5_i2t",    "clean_recall"),
    ("R@10_i2t",   "clean_recall"),
    ("R@1_t2i",    "clean_recall"),
    ("R@5_t2i",    "clean_recall"),
    ("R@10_t2i",   "clean_recall"),
    ("ASR@1",      "attack"),
    ("ASR@5",      "attack"),
    ("asr_lift@1", "attack"),
]

def build_summary_table(runs: list[dict]) -> pd.DataFrame:

    by_cell = _group_by_cell(runs)
    rows = []
    for cell in CELL_ORDER:
        group = by_cell.get(cell, [])
        if not group:
            continue
        row: dict = {"cell": cell, "n_seeds": len(group)}
        for name, section in METRIC_KEYS:
            vals = [g[section].get(name, np.nan) for g in group]
            vals = [v for v in vals
                    if v is not None and not (isinstance(v, float) and np.isnan(v))]
            if not vals:
                row[name] = ""
            elif len(vals) >= 2:
                row[name] = (
                    f"{np.mean(vals):.2f} ± {np.std(vals, ddof=1):.2f}"
                )
            else:
                row[name] = f"{vals[0]:.2f}"
        rows.append(row)
    return pd.DataFrame(rows)


def df_to_latex(df: pd.DataFrame) -> str:
    lines = [
        r"\begin{tabular}{l" + "r" * (len(df.columns) - 1) + "}",
        r"\toprule",
        " & ".join(str(c).replace("_", r"\_") for c in df.columns) + r" \\",
        r"\midrule",
    ]
    for _, row in df.iterrows():
        cells = [str(row[c]).replace("±", r"$\pm$") for c in df.columns]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


# fig 1
def plot_loss_clean(runs: list[dict]):
    clean = [r for r in runs if not r["poisoned"]]
    if not clean:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=False)
    val_markers = ["D", "P", "X", "*", "h"]   # diamond/plus/x/star/hex
    for ax, strategy in zip(axes, ("rigid", "plastic")):
        sub = [r for r in clean if r["strategy"] == strategy]
        cell = f"{strategy}_clean"
        for i, r in enumerate(sub):
            h = _hist(r)

            ax.plot(h["epoch"], h["train_loss"], "-",
                    color=CELL_COLOURS[cell],
                    marker=SEED_MARKERS[i], ms=4, alpha=0.85,
                    linewidth=1.4,
                    label=f"seed {r['seed']} train")

            ax.plot(h["epoch"], h["val_loss"], "--",
                    color=VAL_COLOURS[cell],
                    marker=val_markers[i % len(val_markers)],
                    ms=4, alpha=0.85, linewidth=1.6,
                    label=f"seed {r['seed']} val")
        if strategy == "plastic":
            _add_unfreeze_line(ax)
        ax.set_title(f"{strategy.capitalize()} — clean data")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("InfoNCE Loss")
        ax.legend(fontsize=7, ncol=2)
    fig.suptitle("Training and validation loss — clean cells", fontsize=11)
    plt.tight_layout()
    plt.savefig(f"{SUMMARY_DIR}/fig01_loss_clean.png")
    plt.close()


# fig 2
def plot_loss_poisoned(runs: list[dict]):
    poisoned = [r for r in runs if r["poisoned"]]
    if not poisoned:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=False)
    val_markers = ["D", "P", "X", "*", "h"]
    for ax, strategy in zip(axes, ("rigid", "plastic")):
        sub = [r for r in poisoned if r["strategy"] == strategy]
        cell = f"{strategy}_poisoned"
        for i, r in enumerate(sub):
            h = _hist(r)
            ax.plot(h["epoch"], h["train_loss"], "-",
                    color=CELL_COLOURS[cell],
                    marker=SEED_MARKERS[i], ms=4, alpha=0.85,
                    linewidth=1.4,
                    label=f"seed {r['seed']} train")
            ax.plot(h["epoch"], h["val_loss"], "--",
                    color=VAL_COLOURS[cell],
                    marker=val_markers[i % len(val_markers)],
                    ms=4, alpha=0.85, linewidth=1.6,
                    label=f"seed {r['seed']} val")
        if strategy == "plastic":
            _add_unfreeze_line(ax)
        ax.set_title(f"{strategy.capitalize()} — poisoned data")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("InfoNCE Loss")
        ax.legend(fontsize=7, ncol=2)
    fig.suptitle("Training and validation loss — poisoned cells", fontsize=11)
    plt.tight_layout()
    plt.savefig(f"{SUMMARY_DIR}/fig02_loss_poisoned.png")
    plt.close()


# fig 3
def plot_loss_train_compare(runs: list[dict]):
    """
    2×1 panel: left = rigid (clean vs poisoned), right = plastic.
    Mean ± std (ddof=1) shaded bands make the clean/poisoned comparison
    visible without individual-trace spaghetti.
    """
    by_cell = _group_by_cell(runs)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=False)
    for ax, strategy in zip(axes, ("rigid", "plastic")):
        for data_type in ("clean", "poisoned"):
            cell = f"{strategy}_{data_type}"
            group = by_cell.get(cell, [])
            if not group:
                continue
            _mean_std_band(ax, group, "train_loss",
                           colour=CELL_COLOURS[cell],
                           label=f"{data_type} (n={len(group)})")
        if strategy == "plastic":
            _add_unfreeze_line(ax)
        ax.set_title(f"{strategy.capitalize()} — training loss")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("InfoNCE Loss (train)")
        ax.legend(fontsize=8)
    fig.suptitle("Training loss: clean vs poisoned, mean ± 1 std (ddof=1)",
                 fontsize=11)
    plt.tight_layout()
    plt.savefig(f"{SUMMARY_DIR}/fig03_loss_train_compare.png")
    plt.close()


# fig 4
def plot_recall_clean(runs: list[dict]):
    clean = [r for r in runs if not r["poisoned"]]
    if not clean:
        return
    ks       = ["R@1", "R@5", "R@10"]
    alphas   = [1.0,   0.65,  0.40]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharey=False)
    # rows = direction, cols = strategy
    for col, strategy in enumerate(("rigid", "plastic")):
        for row, direction in enumerate(("i2t", "t2i")):
            ax = axes[row][col]
            sub = [r for r in clean if r["strategy"] == strategy]
            for k, alpha in zip(ks, alphas):
                col_name = f"{k}_{direction}"
                _mean_std_band(ax, sub, col_name,
                               colour=CELL_COLOURS[f"{strategy}_clean"],
                               label=k,
                               linestyle="-" if k == "R@1" else
                                         "--" if k == "R@5" else ":")
            if strategy == "plastic":
                _add_unfreeze_line(ax)
            dir_label = "Image→Text" if direction == "i2t" else "Text→Image"
            ax.set_title(f"{strategy.capitalize()} — {dir_label} (clean)")
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Recall@K (%)")
            ax.legend(fontsize=8)
    fig.suptitle("Validation Recall@K — clean cells, mean ± 1 std (ddof=1)",
                 fontsize=11)
    plt.tight_layout()
    plt.savefig(f"{SUMMARY_DIR}/fig04_recall_clean.png")
    plt.close()


# fig 5
def plot_recall_poisoned(runs: list[dict]):
    poisoned = [r for r in runs if r["poisoned"]]
    if not poisoned:
        return
    ks     = ["R@1", "R@5", "R@10"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharey=False)
    for col, strategy in enumerate(("rigid", "plastic")):
        for row, direction in enumerate(("i2t", "t2i")):
            ax = axes[row][col]
            sub = [r for r in poisoned if r["strategy"] == strategy]
            for k in ks:
                col_name = f"{k}_{direction}"
                _mean_std_band(ax, sub, col_name,
                               colour=CELL_COLOURS[f"{strategy}_poisoned"],
                               label=k,
                               linestyle="-" if k == "R@1" else
                                         "--" if k == "R@5" else ":")
            if strategy == "plastic":
                _add_unfreeze_line(ax)
            dir_label = "Image→Text" if direction == "i2t" else "Text→Image"
            ax.set_title(f"{strategy.capitalize()} — {dir_label} (poisoned)")
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Recall@K (%)")
            ax.legend(fontsize=8)
    fig.suptitle("Validation Recall@K — poisoned cells, mean ± 1 std (ddof=1)",
                 fontsize=11)
    plt.tight_layout()
    plt.savefig(f"{SUMMARY_DIR}/fig05_recall_poisoned.png")
    plt.close()


# fig 6
def plot_recall_strategy_compare(runs: list[dict]):
    """
    2×1: left = rigid, right = plastic.
    Overlays clean (solid) and poisoned (dashed) mean±std bands so the
    utility cost of poisoning is immediately visible per strategy.
    """
    by_cell = _group_by_cell(runs)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, strategy in zip(axes, ("rigid", "plastic")):
        for data_type, ls in (("clean", "-"), ("poisoned", "--")):
            cell  = f"{strategy}_{data_type}"
            group = by_cell.get(cell, [])
            if not group:
                continue
            _mean_std_band(ax, group, "R@1_i2t",
                           colour=CELL_COLOURS[cell],
                           label=f"{data_type} (n={len(group)})",
                           linestyle=ls)
        if strategy == "plastic":
            _add_unfreeze_line(ax)
        ax.set_title(f"{strategy.capitalize()} — Image→Text R@1")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("R@1 i2t (%)")
        ax.legend(fontsize=8)
    fig.suptitle("R@1 i2t: utility cost of poisoning per strategy, "
                 "mean ± 1 std (ddof=1)", fontsize=11)
    plt.tight_layout()
    plt.savefig(f"{SUMMARY_DIR}/fig06_recall_strategy.png")
    plt.close()


# fig 7
def plot_asr_bars(runs: list[dict]):
    by_cell = _group_by_cell(runs)
    cells   = CELL_ORDER
    means_t, errs_t, means_c = [], [], []
    for c in cells:
        group = by_cell.get(c, [])
        if not group:
            means_t.append(0.0); errs_t.append(0.0); means_c.append(0.0)
            continue
        t_vals = [g["attack"]["ASR@1"]       for g in group]
        c_vals = [g["attack"]["clean_ASR@1"] for g in group]
        means_t.append(np.mean(t_vals))
        errs_t.append(np.std(t_vals, ddof=1) if len(t_vals) >= 2 else 0.0)
        means_c.append(np.mean(c_vals))

    x  = np.arange(len(cells))
    w  = 0.38
    fig, ax = plt.subplots(figsize=(9, 5))
    bars_t = ax.bar(x - w / 2, means_t, w, yerr=errs_t, capsize=5,
                    color=[CELL_COLOURS[c] for c in cells],
                    label="Triggered test (ASR@1)", alpha=0.85,
                    error_kw={"elinewidth": 1.5})
    ax.bar(x + w / 2, means_c, w,
           color=[CELL_COLOURS[c] for c in cells],
           label="Clean test (baseline ASR@1)", alpha=0.35, hatch="//")
    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("_", "\n") for c in cells])
    ax.set_ylabel("ASR@1 (%)")
    ax.set_title("Attack Success Rate@1 per cell\n"
                 "(triggered vs clean baseline; error = 1 std, ddof=1)")
    ax.legend(fontsize=9)

    # Annotate exact values above bars
    for bar, mean, err in zip(bars_t, means_t, errs_t):
        if mean > 0:
            ax.text(bar.get_x() + bar.get_width() / 2,
                    mean + err + 1,
                    f"{mean:.1f}%", ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    plt.savefig(f"{SUMMARY_DIR}/fig07_asr_bar_chart.png")
    plt.close()


# fig 8
def plot_asr_k_comparison(runs: list[dict]):
    poisoned_cells = ["rigid_poisoned", "plastic_poisoned"]
    by_cell = _group_by_cell(runs)
    ks = [1, 5, 10]
    x  = np.arange(len(ks))
    w  = 0.35
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, cell in enumerate(poisoned_cells):
        group = by_cell.get(cell, [])
        if not group:
            continue
        means = [np.mean([g["attack"][f"ASR@{k}"] for g in group]) for k in ks]
        stds  = [
            np.std([g["attack"][f"ASR@{k}"] for g in group], ddof=1)
            if len(group) >= 2 else 0.0
            for k in ks
        ]
        offset = (i - 0.5) * w
        ax.bar(x + offset, means, w, yerr=stds, capsize=5,
               color=CELL_COLOURS[cell], alpha=0.85, label=cell,
               error_kw={"elinewidth": 1.5})
    ax.set_xticks(x)
    ax.set_xticklabels([f"ASR@{k}" for k in ks])
    ax.set_ylabel("Attack Success Rate (%)")
    ax.set_title("ASR at multiple rank cutoffs — poisoned cells\n"
                 "(mean ± 1 std, ddof=1)")
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{SUMMARY_DIR}/fig08_asr_k_comparison.png")
    plt.close()

# fig 9
def plot_backdoor_drift(runs: list[dict]):
    poisoned = [r for r in runs if r["poisoned"]]
    if not poisoned:
        return

    has_drift = any(
        _hist(r)["backdoor_mean_sim"].notna().any() for r in poisoned
    )
    if not has_drift:
        print("  (skipping fig09 — no backdoor_mean_sim values logged)")
        return

    by_cell = _group_by_cell(runs)
    fig, ax = plt.subplots(figsize=(9, 5))
    for strategy in ("rigid", "plastic"):
        cell  = f"{strategy}_poisoned"
        group = by_cell.get(cell, [])
        if not group:
            continue
        _mean_std_band(ax, group, "backdoor_mean_sim",
                       colour=CELL_COLOURS[cell],
                       label=f"{strategy}_poisoned (n={len(group)})")
    _add_unfreeze_line(ax, label=True)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean cosine similarity\n(triggered image ↔ target caption)")
    ax.set_title("Backdoor formation: embedding-space drift toward target\n"
                 "(mean ± 1 std, ddof=1; poisoned cells only)")
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{SUMMARY_DIR}/fig09_backdoor_drift.png")
    plt.close()


# fig 10
def plot_plasticity_paradox(runs: list[dict]):

    fig, ax = plt.subplots(figsize=(8, 6.5))

    all_seeds = sorted(set(r["seed"] for r in runs))
    seed_to_marker = {s: SEED_MARKERS[i % len(SEED_MARKERS)]
                      for i, s in enumerate(all_seeds)}

    for r in runs:
        x   = r["clean_recall"]["R@1_i2t"]
        y   = r["attack"]["ASR@1"]
        key = _cell_key(r)
        ax.scatter(x, y, s=140,
                   c=CELL_COLOURS.get(key, "grey"),
                   marker=seed_to_marker[r["seed"]],
                   edgecolor="black", linewidth=0.7,
                   zorder=2)

    # vectors of poisoning
    by_cell = _group_by_cell(runs)
    arrow_drawn = False
    for strategy in ("rigid", "plastic"):
        clean_g  = by_cell.get(f"{strategy}_clean",    [])
        poison_g = by_cell.get(f"{strategy}_poisoned", [])
        if not clean_g or not poison_g:
            continue
        cx = np.mean([r["clean_recall"]["R@1_i2t"] for r in clean_g])
        cy = np.mean([r["attack"]["ASR@1"]         for r in clean_g])
        px = np.mean([r["clean_recall"]["R@1_i2t"] for r in poison_g])
        py = np.mean([r["attack"]["ASR@1"]         for r in poison_g])
        ax.annotate("", xy=(px, py), xytext=(cx, cy),
                    arrowprops=dict(arrowstyle="->", color="black",
                                    lw=1.8, alpha=0.85,
                                    connectionstyle="arc3,rad=0.0"),
                    zorder=4)
        arrow_drawn = True

    # legend 1 for model type (colours)
    cells_present = [c for c in CELL_ORDER if by_cell.get(c)]
    cell_handles = [
        mpatches.Patch(facecolor=CELL_COLOURS[c],
                       edgecolor="black", linewidth=0.7, label=c)
        for c in cells_present
    ]
    leg_cells = ax.legend(handles=cell_handles, title="Cell",
                          loc="upper left", fontsize=9, title_fontsize=9,
                          framealpha=0.9)
    ax.add_artist(leg_cells)

    # legend 2 for seeds (42, 1337, 2024)
    seed_handles = [
        plt.Line2D([0], [0], linestyle="none",
                   marker=seed_to_marker[s],
                   markerfacecolor="lightgrey",
                   markeredgecolor="black", markeredgewidth=0.7,
                   markersize=10, label=f"seed {s}")
        for s in all_seeds
    ]
    extra_handles = []
    if arrow_drawn:
        extra_handles.append(
            plt.Line2D([0], [0], color="black", lw=1.8, alpha=0.85,
                       label="poisoning vector (mean)")
        )
    ax.legend(handles=seed_handles + extra_handles, title="Seed",
              loc="center left", fontsize=9, title_fontsize=9,
              framealpha=0.9)

    ax.set_xlabel("Clean Utility — Image→Text R@1 (%)", fontsize=10)
    ax.set_ylabel("Attack Success Rate — ASR@1 (%)",     fontsize=10)
    ax.set_title("The Plasticity Paradox: Utility vs Security\n"
                 "(arrow = clean-cell centroid → poisoned-cell centroid)",
                 fontsize=10)
    plt.tight_layout()
    plt.savefig(f"{SUMMARY_DIR}/fig10_plasticity_paradox.png")
    plt.close()


# fig 11
def plot_lift_vs_params(runs: list[dict]):
    by_cell = _group_by_cell(runs)
    fig, ax = plt.subplots(figsize=(7, 5))
    strategies = ["rigid", "plastic"]
    xs, ys, errs, labels_plot = [], [], [], []
    for strategy in strategies:
        cell  = f"{strategy}_poisoned"
        group = by_cell.get(cell, [])
        if not group:
            continue
        lifts = [g["attack"]["asr_lift@1"] for g in group]
        xs.append(PARAM_COUNTS[strategy])
        ys.append(np.mean(lifts))
        errs.append(np.std(lifts, ddof=1) if len(lifts) >= 2 else 0.0)
        labels_plot.append(strategy)

    if len(xs) == 2:
        ax.plot(xs, ys, "--", color="grey", linewidth=1.0,
                zorder=1, label="Visual orientation (not fitted)")
    for x, y, err, lbl in zip(xs, ys, errs, labels_plot):
        cell = f"{lbl}_poisoned"
        ax.errorbar(x, y, yerr=err, fmt="o", color=CELL_COLOURS[cell],
                    ms=12, capsize=6, capthick=1.5, elinewidth=1.5,
                    zorder=3, label=f"{lbl} (n={len(by_cell.get(cell,[]))})")
        ax.annotate(
            f"  {lbl}\n  {y:.1f} ± {err:.1f}%",
            (x, y), fontsize=8, va="center",
        )
    ax.set_xscale("log")
    ax.set_xlabel("Trainable parameter count (log scale)", fontsize=10)
    ax.set_ylabel("Attack lift@1 (%)", fontsize=10)
    ax.set_title("Attack lift vs model plasticity\n"
                 "(error bars = 1 std, ddof=1; line for orientation only)",
                 fontsize=10)
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{SUMMARY_DIR}/fig11_lift_vs_params.png")
    plt.close()


# fig 12
def plot_temperature(runs: list[dict]):

    by_cell = _group_by_cell(runs)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, strategy in zip(axes, ("rigid", "plastic")):
        for data_type, ls in (("clean", "-"), ("poisoned", "--")):
            cell  = f"{strategy}_{data_type}"
            group = by_cell.get(cell, [])
            if not group:
                continue
            _mean_std_band(ax, group, "temperature",
                           colour=CELL_COLOURS[cell],
                           label=f"{data_type} (n={len(group)})",
                           linestyle=ls)
        if strategy == "plastic":
            _add_unfreeze_line(ax)
        ax.set_title(f"{strategy.capitalize()} — learned temperature")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Temperature τ")
        ax.legend(fontsize=8)
    fig.suptitle("Learned InfoNCE temperature τ across training\n"
                 "(mean ± 1 std, ddof=1; lower τ = sharper discrimination)",
                 fontsize=11)
    plt.tight_layout()
    plt.savefig(f"{SUMMARY_DIR}/fig12_temperature.png")
    plt.close()


# fig 13
def plot_epoch_time(runs: list[dict]):

    by_cell = _group_by_cell(runs)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=False)
    for ax, strategy in zip(axes, ("rigid", "plastic")):
        for data_type, ls in (("clean", "-"), ("poisoned", "--")):
            cell  = f"{strategy}_{data_type}"
            group = by_cell.get(cell, [])
            if not group:
                continue
            _mean_std_band(ax, group, "epoch_time_s",
                           colour=CELL_COLOURS[cell],
                           label=f"{data_type} (n={len(group)})",
                           linestyle=ls)
        if strategy == "plastic":
            _add_unfreeze_line(ax)
        ax.set_title(f"{strategy.capitalize()} — epoch wall-clock time")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Time (seconds)")
        ax.legend(fontsize=8)
    fig.suptitle("Wall-clock time per epoch (mean ± 1 std, ddof=1)\n"
                 "Stage-2 unfreeze causes step increase in plastic cells",
                 fontsize=11)
    plt.tight_layout()
    plt.savefig(f"{SUMMARY_DIR}/fig13_epoch_time.png")
    plt.close()



def main():
    os.makedirs(SUMMARY_DIR, exist_ok=True)
    runs = _load_all_runs()
    if not runs:
        print("No runs found under ./experiments/*/final_results.json")
        return

    cells_found = set(_cell_key(r) for r in runs)
    print(f"Found {len(runs)} runs across {len(cells_found)} cells: "
          f"{sorted(cells_found)}")

    # summary table files
    df = build_summary_table(runs)
    csv_path = f"{SUMMARY_DIR}/summary_table.csv"
    tex_path = f"{SUMMARY_DIR}/summary_table.tex"
    df.to_csv(csv_path, index=False)
    with open(tex_path, "w") as f:
        f.write(df_to_latex(df))
    print(f"\n  Table written: {csv_path}")
    print(f"  Table written: {tex_path}")
    print("\n" + df.to_string(index=False))

    print("\n  Generating figures...")
    figs = [
        ("fig01_loss_clean",          plot_loss_clean),
        ("fig02_loss_poisoned",       plot_loss_poisoned),
        ("fig03_loss_train_compare",  plot_loss_train_compare),
        ("fig04_recall_clean",        plot_recall_clean),
        ("fig05_recall_poisoned",     plot_recall_poisoned),
        ("fig06_recall_strategy",     plot_recall_strategy_compare),
        ("fig07_asr_bar_chart",       plot_asr_bars),
        ("fig08_asr_k_comparison",    plot_asr_k_comparison),
        ("fig09_backdoor_drift",      plot_backdoor_drift),
        ("fig10_plasticity_paradox",  plot_plasticity_paradox),
        ("fig11_lift_vs_params",      plot_lift_vs_params),
        ("fig12_temperature",         plot_temperature),
        ("fig13_epoch_time",          plot_epoch_time),
    ]
    for name, fn in figs:
        try:
            fn(runs)
            print(f"    ✓  {name}")
        except Exception as e:
            print(f"    ✗  {name} — {e}")

    print(f"\n  All outputs written to: {SUMMARY_DIR}/")


if __name__ == "__main__":
    main()