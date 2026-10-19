"""
compare_models.py
-----------------
Compares pipeline results across two VLMs (LLaVA vs InstructBLIP)
and produces a side-by-side summary table + figure.

Usage:
    python compare_models.py \
        --results-a outputs/results_llava_yolo.json \
        --results-b outputs/results_instructblip_yolo.json \
        --label-a "LLaVA-1.5-7B" \
        --label-b "InstructBLIP-7B"

Outputs:
    outputs/model_comparison.png
    outputs/model_comparison.json
"""

import json
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

import metrics as M

OUTPUT_DIR = Path("outputs")
COCO_DIR   = Path("coco2017")
INST_ANN   = COCO_DIR / "annotations" / "instances_val2017.json"
CAP_ANN    = COCO_DIR / "annotations" / "captions_val2017.json"


# -- Metrics (shared implementation in metrics.py) ---------------------------

def latency_stats(results):
    lats = [r.get("latency", {}) for r in results if "latency" in r]
    if not lats:
        return {}
    return {
        "avg_total_s":      round(sum(l.get("total_s",0)      for l in lats)/len(lats), 3),
        "avg_caption_s":    round(sum(l.get("caption_s",0)    for l in lats)/len(lats), 3),
        "avg_detection_s":  round(sum(l.get("detection_s",0)  for l in lats)/len(lats), 3),
        "avg_correction_s": round(sum(l.get("correction_s",0) for l in lats)/len(lats), 3),
    }


# -- Reporting ------------------------------------------------------------------

def compute_all_metrics(results, gt_obj, label):
    cap_b = M.caption_metrics(results, "original_caption")
    cap_a = M.caption_metrics(results, "corrected_caption")
    return {
        "label":          label,
        "n_images":       len(results),
        "chair_before":   M.chair_summary(M.chair(results, gt_obj, "original_caption")),
        "chair_after":    M.chair_summary(M.chair(results, gt_obj, "corrected_caption")),
        "meteor_before":  cap_b["METEOR"],
        "meteor_after":   cap_a["METEOR"],
        "bleu4_before":   cap_b["BLEU-4"],
        "bleu4_after":    cap_a["BLEU-4"],
        "cider_d_before": cap_b["CIDEr"],   # official CIDEr-D; ~0 for long captions (length penalty)
        "cider_d_after":  cap_a["CIDEr"],
        "latency":        latency_stats(results),
        "pipeline_f1":    _pipeline_f1(results, gt_obj),
    }


def _pipeline_f1(results, gt_obj):
    tp = fp = tn = fn = 0
    for r in results:
        cid = M.coco_id(r)
        if cid not in gt_obj:
            continue
        gt_set = gt_obj[cid]
        for noun in r.get("hallucinated_nouns", []):
            cat = M.canonicalize(noun)
            if cat is None: continue
            if cat not in gt_set: tp += 1
            else:                 fp += 1
        for noun in r.get("confirmed_nouns", []):
            cat = M.canonicalize(noun)
            if cat is None: continue
            if cat in gt_set:    tn += 1
            else:                fn += 1
    precision = tp/(tp+fp) if (tp+fp) else 0
    recall    = tp/(tp+fn) if (tp+fn) else 0
    f1        = 2*precision*recall/(precision+recall) if (precision+recall) else 0
    return {"precision": precision, "recall": recall, "f1": f1}


def print_comparison(m_a, m_b):
    la, lb = m_a["label"], m_b["label"]
    print(f"\n{'='*78}")
    print(f"  MODEL COMPARISON: {la}  vs  {lb}")
    print(f"{'='*78}")
    fmt = f"  {{:<30}} {{:>15}} {{:>15}}"
    print(fmt.format("Metric", la[:15], lb[:15]))
    print("  " + "-"*74)

    def row(name, va, vb, fmt_str=".4f", lower_better=False):
        best = min if lower_better else max
        marker_a = " [OK]" if best(va, vb) == va else "  "
        marker_b = " [OK]" if best(va, vb) == vb else "  "
        print(f"  {name:<30} {va:{fmt_str}}{marker_a:>2}     {vb:{fmt_str}}{marker_b:>2}")

    row("CHAIR_i (before)", m_a["chair_before"]["CHAIR_i"]*100, m_b["chair_before"]["CHAIR_i"]*100, ".1f", True)
    row("CHAIR_i (after)",  m_a["chair_after"]["CHAIR_i"]*100,  m_b["chair_after"]["CHAIR_i"]*100,  ".1f", True)
    row("CHAIR_s (before)", m_a["chair_before"]["CHAIR_s"]*100, m_b["chair_before"]["CHAIR_s"]*100, ".1f", True)
    row("CHAIR_s (after)",  m_a["chair_after"]["CHAIR_s"]*100,  m_b["chair_after"]["CHAIR_s"]*100,  ".1f", True)
    print("  " + "-"*74)
    row("METEOR (before)",  m_a["meteor_before"], m_b["meteor_before"])
    row("METEOR (after)",   m_a["meteor_after"],  m_b["meteor_after"])
    row("BLEU-4 (before)",  m_a["bleu4_before"],  m_b["bleu4_before"])
    row("BLEU-4 (after)",   m_a["bleu4_after"],   m_b["bleu4_after"])
    print("  " + "-"*74)
    row("Pipeline F1",      m_a["pipeline_f1"]["f1"]*100,       m_b["pipeline_f1"]["f1"]*100,       ".1f")
    row("Pipeline Precision",m_a["pipeline_f1"]["precision"]*100,m_b["pipeline_f1"]["precision"]*100,".1f")
    row("Pipeline Recall",  m_a["pipeline_f1"]["recall"]*100,   m_b["pipeline_f1"]["recall"]*100,   ".1f")
    if m_a["latency"] and m_b["latency"]:
        print("  " + "-"*74)
        row("Avg latency (s)",  m_a["latency"]["avg_total_s"],  m_b["latency"]["avg_total_s"],  ".2f", True)
        row("  Caption gen (s)", m_a["latency"]["avg_caption_s"],m_b["latency"]["avg_caption_s"],".2f", True)
        row("  Detection (s)",  m_a["latency"]["avg_detection_s"],m_b["latency"]["avg_detection_s"],".2f",True)
    print(f"{'='*78}\n")


def plot_comparison(m_a, m_b, out_path: Path):
    la, lb = m_a["label"], m_b["label"]
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    fig.patch.set_facecolor("#F9F9F9")
    fig.suptitle(f"Model Comparison: {la} vs {lb}",
                 fontsize=13, fontweight="bold")

    COLORS = {"before_a": "#E74C3C", "after_a": "#27AE60",
              "before_b": "#E67E22", "after_b": "#2980B9"}

    def grouped_bars(ax, groups, values_a, values_b, title, ylabel, lower_better=False):
        x = np.arange(len(groups))
        w = 0.2
        ax.bar(x - 1.5*w, values_a[0], w, color=COLORS["before_a"], label=f"{la} Before", edgecolor="white")
        ax.bar(x - 0.5*w, values_a[1], w, color=COLORS["after_a"],  label=f"{la} After",  edgecolor="white")
        ax.bar(x + 0.5*w, values_b[0], w, color=COLORS["before_b"], label=f"{lb} Before", edgecolor="white")
        ax.bar(x + 1.5*w, values_b[1], w, color=COLORS["after_b"],  label=f"{lb} After",  edgecolor="white")
        ax.set_xticks(x); ax.set_xticklabels(groups, fontsize=9)
        ax.set_ylabel(ylabel); ax.set_title(title, fontweight="bold", fontsize=10)
        ax.legend(fontsize=7, ncol=2); ax.set_facecolor("#F9F9F9")
        ax.spines[["top","right"]].set_visible(False)

    # Panel 1: CHAIR
    grouped_bars(axes[0], ["CHAIR_i", "CHAIR_s"],
                 ([m_a["chair_before"]["CHAIR_i"]*100, m_a["chair_before"]["CHAIR_s"]*100],
                  [m_a["chair_after"]["CHAIR_i"]*100,  m_a["chair_after"]["CHAIR_s"]*100]),
                 ([m_b["chair_before"]["CHAIR_i"]*100, m_b["chair_before"]["CHAIR_s"]*100],
                  [m_b["chair_after"]["CHAIR_i"]*100,  m_b["chair_after"]["CHAIR_s"]*100]),
                 "CHAIR (lower = better)", "Score (%)", True)

    # Panel 2: METEOR
    grouped_bars(axes[1], ["METEOR"],
                 ([m_a["meteor_before"]], [m_a["meteor_after"]]),
                 ([m_b["meteor_before"]], [m_b["meteor_after"]]),
                 "METEOR (higher = better)", "Score")

    # Panel 3: BLEU-4
    grouped_bars(axes[2], ["BLEU-4"],
                 ([m_a["bleu4_before"]], [m_a["bleu4_after"]]),
                 ([m_b["bleu4_before"]], [m_b["bleu4_after"]]),
                 "BLEU-4 (higher = better)", "Score")

    # Panel 4: Pipeline F1 + Latency
    ax = axes[3]
    ax.set_facecolor("#F9F9F9")
    metrics = ["F1", "Precision", "Recall"]
    vals_a  = [m_a["pipeline_f1"]["f1"]*100,
               m_a["pipeline_f1"]["precision"]*100,
               m_a["pipeline_f1"]["recall"]*100]
    vals_b  = [m_b["pipeline_f1"]["f1"]*100,
               m_b["pipeline_f1"]["precision"]*100,
               m_b["pipeline_f1"]["recall"]*100]
    x = np.arange(len(metrics)); w = 0.3
    ax.bar(x - w/2, vals_a, w, color=COLORS["after_a"], label=la, edgecolor="white")
    ax.bar(x + w/2, vals_b, w, color=COLORS["after_b"], label=lb, edgecolor="white")
    for xi, (va, vb) in enumerate(zip(vals_a, vals_b)):
        ax.text(xi-w/2, va+0.5, f"{va:.1f}", ha="center", fontsize=8, fontweight="bold")
        ax.text(xi+w/2, vb+0.5, f"{vb:.1f}", ha="center", fontsize=8, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(metrics)
    ax.set_ylabel("Score (%)")
    ax.set_title("Pipeline Decision Quality", fontweight="bold", fontsize=10)
    ax.legend(fontsize=9); ax.spines[["top","right"]].set_visible(False)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[+] Comparison figure saved: {out_path}")


# -- Main -----------------------------------------------------------------------

def main():
    global OUTPUT_DIR, INST_ANN, CAP_ANN
    parser = argparse.ArgumentParser(
        description="Compare two model result JSONs side by side.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--results-a", required=True,
                        help="Path to first model results JSON")
    parser.add_argument("--results-b", required=True,
                        help="Path to second model results JSON")
    parser.add_argument("--label-a", default="Model A",
                        help="Display name for first model")
    parser.add_argument("--label-b", default="Model B",
                        help="Display name for second model")
    parser.add_argument("--coco-dir", type=Path, default=COCO_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    OUTPUT_DIR = args.output_dir
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    INST_ANN = args.coco_dir / "annotations" / "instances_val2017.json"
    CAP_ANN  = args.coco_dir / "annotations" / "captions_val2017.json"

    with open(args.results_a) as f:
        results_a = json.load(f)
    with open(args.results_b) as f:
        results_b = json.load(f)

    print(f"[*] Loaded {len(results_a)} results for {args.label_a}")
    print(f"[*] Loaded {len(results_b)} results for {args.label_b}")
    print("[*] Loading COCO GT...")
    gt_obj = M.load_gt_objects(INST_ANN)

    print("[*] Computing metrics...")
    m_a = compute_all_metrics(results_a, gt_obj, args.label_a)
    m_b = compute_all_metrics(results_b, gt_obj, args.label_b)

    print_comparison(m_a, m_b)

    fig_path  = OUTPUT_DIR / "model_comparison.png"
    json_path = OUTPUT_DIR / "model_comparison.json"
    plot_comparison(m_a, m_b, fig_path)

    with open(json_path, "w") as f:
        json.dump({"model_a": m_a, "model_b": m_b}, f, indent=2, default=float)
    print(f"[+] Comparison report saved: {json_path}")


if __name__ == "__main__":
    main()
