"""
analyze_seed_robustness.py
--------------------------
Runs the evaluate_with_gt metrics across multiple random seeds to
measure result stability (mean ± std). Does NOT re-run the pipeline —
instead it re-samples from an existing large results JSON to simulate
different seeds cheaply.

Requires a results JSON with enough images (e.g. 200+) to subsample.

Usage:
    python analyze_seed_robustness.py \
        --results outputs/results_llava_yolo.json \
        --coco-dir coco2017 \
        --seeds 42 123 7 999 2024 \
        --subsample 100
"""

import json
import math
import random
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

import metrics as M


# -- Metrics (shared implementation in metrics.py) ---------------------------

def compute_pipeline_f1(results, gt_obj):
    tp=fp=tn=fn=0
    for r in results:
        cid=M.coco_id(r)
        if cid not in gt_obj: continue
        gt_set=gt_obj[cid]
        for noun in r.get("hallucinated_nouns",[]):
            cat=M.canonicalize(noun)
            if cat is None: continue
            if cat not in gt_set: tp+=1
            else: fp+=1
        for noun in r.get("confirmed_nouns",[]):
            cat=M.canonicalize(noun)
            if cat is None: continue
            if cat in gt_set: tn+=1
            else: fn+=1
    prec = tp/(tp+fp) if (tp+fp) else 0
    rec  = tp/(tp+fn) if (tp+fn) else 0
    f1   = 2*prec*rec/(prec+rec) if (prec+rec) else 0
    return {"precision": prec, "recall": rec, "f1": f1}

def metrics_for_subset(subset, gt_obj):
    before = M.chair(subset, gt_obj, "original_caption")
    after  = M.chair(subset, gt_obj, "corrected_caption")
    pf1    = compute_pipeline_f1(subset, gt_obj)
    return {
        "CHAIR_i_before":  before["CHAIR_i"],
        "CHAIR_i_after":   after["CHAIR_i"],
        "CHAIR_s_before":  before["CHAIR_s"],
        "CHAIR_s_after":   after["CHAIR_s"],
        "F1":              pf1["f1"],
        "Precision":       pf1["precision"],
        "Recall":          pf1["recall"],
    }


# -- Main -----------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--results",    required=True,
                        help="Path to results JSON (should have 150+ images)")
    parser.add_argument("--coco-dir",   type=Path, default=Path("coco2017"))
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--seeds",      type=int,  nargs="+",
                        default=[42, 123, 7, 999, 2024],
                        help="Random seeds to use")
    parser.add_argument("--subsample",  type=int, default=100,
                        help="How many results to sample per seed "
                             "(must be <= total results)")
    parser.add_argument("--dpi",        type=int, default=300)
    return parser.parse_args()


def main():
    args  = parse_args()
    rpath = Path(args.results)
    odir  = args.output_dir or rpath.parent
    odir.mkdir(parents=True, exist_ok=True)
    stem  = rpath.stem

    print(f"[*] Loading results from {rpath}...")
    with open(rpath) as f:
        all_results = json.load(f)
    n_total = len(all_results)
    print(f"[+] {n_total} results loaded.")

    if args.subsample > n_total:
        print(f"[!] --subsample {args.subsample} > available {n_total}. "
              f"Using all {n_total}.")
        args.subsample = n_total

    print(f"[*] Loading COCO GT from {args.coco_dir}...")
    gt_obj = M.load_gt_objects(args.coco_dir / "annotations" / "instances_val2017.json")

    print(f"[*] Running across {len(args.seeds)} seeds "
          f"(subsample={args.subsample} each)...\n")

    metric_keys = ["CHAIR_i_before", "CHAIR_i_after",
                   "CHAIR_s_before", "CHAIR_s_after",
                   "F1", "Precision", "Recall"]

    seed_results = []
    for seed in args.seeds:
        random.seed(seed)
        subset = random.sample(all_results, args.subsample)
        m = metrics_for_subset(subset, gt_obj)
        m["seed"] = seed
        seed_results.append(m)
        print(f"  seed={seed:>5}: CHAIR_i {m['CHAIR_i_before']*100:.1f}%->"
              f"{m['CHAIR_i_after']*100:.1f}%  "
              f"CHAIR_s {m['CHAIR_s_before']*100:.1f}%->{m['CHAIR_s_after']*100:.1f}%  "
              f"F1={m['F1']*100:.1f}%")

    # Compute mean ± std across seeds
    print(f"\n{'='*70}")
    print(f"  SEED ROBUSTNESS SUMMARY  "
          f"(n_seeds={len(args.seeds)}, subsample={args.subsample})")
    print(f"{'='*70}")
    print(f"  {'Metric':<22} {'Mean':>10} {'Std':>8} {'Min':>8} {'Max':>8} {'95% CI'}")
    print("  " + "-"*68)

    agg = {}
    for key in metric_keys:
        vals = [r[key] for r in seed_results]
        mean = np.mean(vals)
        std  = np.std(vals)
        mn   = np.min(vals)
        mx   = np.max(vals)
        ci   = 1.96 * std / math.sqrt(len(vals))
        agg[key] = {"mean": mean, "std": std, "min": mn, "max": mx, "ci95": ci,
                    "values": vals}
        scale, unit = 100, "%"
        print(f"  {key:<22} {mean*scale:>9.2f}{unit} "
              f"{std*scale:>7.2f}{unit} "
              f"{mn*scale:>7.2f}{unit} "
              f"{mx*scale:>7.2f}{unit}  "
              f"±{ci*scale:.2f}{unit}")

    print(f"\n  -> Results are {'STABLE' if agg['CHAIR_i_after']['std'] < 0.02 else 'VARIABLE'} "
          f"across seeds (CHAIR_i std = "
          f"{agg['CHAIR_i_after']['std']*100:.2f} pp)")
    print(f"{'='*70}\n")

    # -- Figure --
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.patch.set_facecolor("#F9F9F9")
    fig.suptitle(f"Seed Robustness Analysis — {stem}\n"
                 f"({len(args.seeds)} seeds × {args.subsample} images each)",
                 fontsize=13, fontweight="bold")

    plot_keys = [
        ("CHAIR_i_before", "CHAIR_i (Before)", "%", 100, "#E74C3C"),
        ("CHAIR_i_after",  "CHAIR_i (After)",  "%", 100, "#27AE60"),
        ("CHAIR_s_before", "CHAIR_s (Before)", "%", 100, "#3498DB"),
        ("CHAIR_s_after",  "CHAIR_s (After)",  "%", 100, "#2980B9"),
        ("F1",             "Pipeline F1",       "%", 100, "#9B59B6"),
        ("Precision",      "Precision",         "%", 100, "#E67E22"),
    ]

    for ax, (key, label, unit, scale, color) in zip(axes.flat, plot_keys):
        ax.set_facecolor("#F9F9F9")
        vals = [r[key]*scale for r in seed_results]
        seeds_str = [str(s) for s in args.seeds]
        mean = np.mean(vals); std = np.std(vals)

        ax.bar(seeds_str, vals, color=color, alpha=0.75,
               edgecolor="white", linewidth=1.2)
        ax.axhline(mean, color="#2C3E50", linestyle="--",
                   linewidth=1.5, label=f"mean={mean:.2f}{unit}")
        ax.fill_between([-0.5, len(args.seeds)-0.5],
                         mean-std, mean+std,
                         alpha=0.15, color=color,
                         label=f"±std={std:.2f}{unit}")

        # Value labels on bars
        for i, v in enumerate(vals):
            ax.text(i, v + (max(vals)-min(vals))*0.02,
                    f"{v:.2f}{unit}", ha="center", fontsize=8, fontweight="bold")

        ax.set_xlabel("Random Seed")
        ax.set_ylabel(f"{label} ({unit})" if unit else label)
        ax.set_title(label, fontweight="bold")
        ax.legend(fontsize=8, framealpha=0.8)
        ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    fig_path = odir / f"{stem}_seed_robustness.png"
    plt.savefig(fig_path, dpi=args.dpi, bbox_inches="tight")
    plt.close()
    print(f"[+] Robustness figure saved: {fig_path}")

    # Save JSON
    report = {
        "seeds":      args.seeds,
        "subsample":  args.subsample,
        "n_total":    n_total,
        "per_seed":   seed_results,
        "aggregated": {k: {
            "mean": agg[k]["mean"], "std": agg[k]["std"],
            "min":  agg[k]["min"],  "max": agg[k]["max"],
            "ci95": agg[k]["ci95"],
        } for k in metric_keys},
    }
    jpath = odir / f"{stem}_seed_robustness.json"
    with open(jpath, "w") as f:
        json.dump(report, f, indent=2)
    print(f"[+] JSON report saved: {jpath}")


if __name__ == "__main__":
    main()
