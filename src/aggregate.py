"""Step 3: collect every run into tables and charts.

Reads results/*/metrics.json (and results/fewshot/*/metrics.json if present)
and writes:
  results/all_runs.csv        one row per run
  results/summary.csv/.md     mean +- std over seeds, per model x augmentation
  figures/lab_vs_field.png    lab vs field accuracy bars
  figures/gap.png             generalization gap (lab - field)
  figures/per_class_f1.png    field F1 per disease for each model
  figures/confusion_field.png confusion matrix of the best model on field images
  figures/fewshot.png         field accuracy vs number of field training images
Usage
  python src/aggregate.py
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from classmap import CLASSES

MODEL_ORDER = ["undergrad_cnn", "cnn", "resnet50", "vit", "vit_base"]
MODEL_LABEL = {"undergrad_cnn": "Undergrad CNN\n(2023 baseline)", "cnn": "Small CNN\n(scratch)", "resnet50": "ResNet-50", "vit": "ViT-S/16", "vit_base": "ViT-B/16"}
AUG_COLOR = {"basic": "#4C78A8", "strong": "#F58518"}


def load_runs(results):
    rows = []
    for f in sorted(glob.glob(os.path.join(results, "*", "metrics.json"))):
        m = json.load(open(f))
        rows.append(m)
    return rows


def fmt(mean, std):
    return f"{100 * mean:.1f} ± {100 * std:.1f}" if not np.isnan(std) else f"{100 * mean:.1f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--figures", default="figures")
    args = ap.parse_args()
    os.makedirs(args.figures, exist_ok=True)

    runs = load_runs(args.results)
    if not runs:
        raise SystemExit("No results found - run train.py first.")
    cols = ["run", "model", "aug", "seed", "lab_acc", "lab_f1", "field_acc", "field_f1",
            "field_all_acc", "field_all_f1", "gap_acc", "gap_f1", "train_minutes"]
    df = pd.DataFrame([{c: r.get(c) for c in cols} for r in runs])
    df.to_csv(os.path.join(args.results, "all_runs.csv"), index=False)

    metrics = ["lab_acc", "lab_f1", "field_acc", "field_f1", "field_all_acc", "field_all_f1", "gap_acc"]
    g = df.groupby(["model", "aug"])[metrics].agg(["mean", "std"])
    g["seeds"] = df.groupby(["model", "aug"]).size()
    order = sorted(g.index, key=lambda t: (MODEL_ORDER.index(t[0]) if t[0] in MODEL_ORDER else 99, t[1]))
    g = g.loc[order]
    g.to_csv(os.path.join(args.results, "summary.csv"))

    # ---- markdown table
    lines = ["| Model | Augmentation | Seeds | Lab acc (%) | Lab macro-F1 | Field acc (%) | Field macro-F1 | "
             "Field acc, all PlantDoc (%) | Gap (pts) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for (m, a), r in g.iterrows():
        lines.append(f"| {MODEL_LABEL.get(m, m).replace(chr(10), ' ')} | {a} | {int(r['seeds'].iloc[0]) if hasattr(r['seeds'], 'iloc') else int(r['seeds'])} | "
                     f"{fmt(r[('lab_acc', 'mean')], r[('lab_acc', 'std')])} | {fmt(r[('lab_f1', 'mean')], r[('lab_f1', 'std')])} | "
                     f"{fmt(r[('field_acc', 'mean')], r[('field_acc', 'std')])} | {fmt(r[('field_f1', 'mean')], r[('field_f1', 'std')])} | "
                     f"{fmt(r[('field_all_acc', 'mean')], r[('field_all_acc', 'std')])} | "
                     f"{100 * r[('gap_acc', 'mean')]:.1f} |")
    md = "\n".join(lines)
    open(os.path.join(args.results, "summary.md"), "w").write(md + "\n")
    print(md)

    labels = [f"{MODEL_LABEL.get(m, m)}\n{a}" for m, a in order]
    x = np.arange(len(order))

    # ---- lab vs field bars
    fig, ax = plt.subplots(figsize=(max(6, 1.5 * len(order)), 4.2))
    for k, (col, name, c) in enumerate([("lab_acc", "Lab (PlantVillage test)", "#54A24B"),
                                        ("field_acc", "Field (PlantDoc test)", "#E45756")]):
        mu, sd = g[(col, "mean")].values * 100, np.nan_to_num(g[(col, "std")].values * 100)
        b = ax.bar(x + (k - 0.5) * 0.38, mu, 0.38, yerr=sd, capsize=3, label=name, color=c)
        ax.bar_label(b, fmt="%.0f", fontsize=8, padding=2)
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Same models, lab photos vs field photos (mean ± std over seeds)")
    ax.legend(loc="lower right", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(args.figures, "lab_vs_field.png"), dpi=150)
    plt.close(fig)

    # ---- gap bars
    fig, ax = plt.subplots(figsize=(max(6, 1.5 * len(order)), 3.8))
    mu, sd = g[("gap_acc", "mean")].values * 100, np.nan_to_num(g[("gap_acc", "std")].values * 100)
    b = ax.bar(x, mu, yerr=sd, capsize=3, color=[AUG_COLOR.get(a, "gray") for _, a in order])
    ax.bar_label(b, fmt="%.1f", fontsize=8, padding=2)
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylabel("Lab − field accuracy (points)")
    ax.set_title("Lab-to-field generalization gap (lower is better)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(args.figures, "gap.png"), dpi=150)
    plt.close(fig)

    # ---- per-class field F1 (averaged over seeds), one column per config
    pc = {}
    for m, a in order:
        rs = [r for r in runs if r["model"] == m and r["aug"] == a]
        per = pd.DataFrame([r["sets"]["field_test"]["per_class_f1"] for r in rs]).mean()
        pc[f"{MODEL_LABEL.get(m, m).replace(chr(10), ' ')} / {a}"] = per
    pc = pd.DataFrame(pc).reindex(CLASSES).dropna(how="all")
    pc = pc.loc[pc.mean(axis=1).sort_values().index]
    fig, ax = plt.subplots(figsize=(1.3 * pc.shape[1] + 3, 0.32 * len(pc) + 1.5))
    im = ax.imshow(pc.values, cmap="viridis", vmin=0, vmax=1, aspect="auto")
    ax.set_yticks(range(len(pc)), [c.replace("_", " ") for c in pc.index], fontsize=8)
    ax.set_xticks(range(pc.shape[1]), pc.columns, rotation=30, ha="right", fontsize=8)
    for i in range(pc.shape[0]):
        for j in range(pc.shape[1]):
            v = pc.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.5, color="white" if v < 0.6 else "black")
    fig.colorbar(im, ax=ax, label="Field F1")
    ax.set_title("Field (PlantDoc) F1 per class — hardest classes at top")
    fig.tight_layout()
    fig.savefig(os.path.join(args.figures, "per_class_f1.png"), dpi=150)
    plt.close(fig)
    pc.to_csv(os.path.join(args.results, "per_class_field_f1.csv"))

    # ---- confusion matrix of best field run
    best = max(runs, key=lambda r: r["field_acc"])
    cm = np.array(best["sets"]["field_test"]["confusion"], dtype=float)
    keep = cm.sum(1) > 0
    cmn = cm[keep][:, keep] / cm[keep].sum(1, keepdims=True)
    names = [c.replace("_", " ") for c, k in zip(CLASSES, keep) if k]
    fig, ax = plt.subplots(figsize=(10, 9))
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(names)), names, rotation=90, fontsize=7)
    ax.set_yticks(range(len(names)), names, fontsize=7)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Field confusion matrix (row-normalised) — best run: {best['run']}")
    fig.tight_layout()
    fig.savefig(os.path.join(args.figures, "confusion_field.png"), dpi=150)
    plt.close(fig)

    # ---- few-shot curve (optional)
    fs = [json.load(open(f)) for f in glob.glob(os.path.join(args.results, "fewshot", "*", "metrics.json"))]
    if fs:
        fdf = pd.DataFrame([{k: r[k] for k in ["base_run", "shots", "n_field_train", "lab_acc", "field_acc", "field_f1"]}
                            for r in fs])
        base = {r["run"]: r for r in runs}
        zero = pd.DataFrame([{"base_run": b, "shots": 0, "n_field_train": 0, "lab_acc": base[b]["lab_acc"],
                              "field_acc": base[b]["field_acc"], "field_f1": base[b]["field_f1"]}
                             for b in fdf["base_run"].unique() if b in base])
        fdf = pd.concat([zero, fdf]).sort_values(["base_run", "n_field_train"])
        fdf.to_csv(os.path.join(args.results, "fewshot_summary.csv"), index=False)
        fig, ax = plt.subplots(figsize=(6.5, 4))
        for b, d in fdf.groupby("base_run"):
            ax.plot(d["n_field_train"], d["field_acc"] * 100, "o-", label=f"{b} — field")
            ax.plot(d["n_field_train"], d["lab_acc"] * 100, "x--", alpha=0.6, label=f"{b} — lab")
        ax.set_xscale("symlog", linthresh=50)
        ax.set_xlabel("PlantDoc training images used for fine-tuning")
        ax.set_ylabel("Accuracy (%)")
        ax.set_title("Closing the gap with a few field photos")
        ax.legend(fontsize=7)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(os.path.join(args.figures, "fewshot.png"), dpi=150)
        plt.close(fig)
        print(fdf.to_string(index=False))
    print(f"\nFigures in {args.figures}/, tables in {args.results}/")


if __name__ == "__main__":
    main()
