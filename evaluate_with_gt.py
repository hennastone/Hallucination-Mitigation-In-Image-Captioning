"""
evaluate_with_gt.py
-------------------
Validates the DGCV pipeline against MS-COCO ground truth annotations.

Answers three critical questions:
  1. Did YOLO miss anything? (detector recall vs GT)
  2. Did LLaVA actually hallucinate, or was the pipeline wrong? (true hallucinations)
  3. Does the corrected caption match human-written captions? (CIDEr-like quality)

Inputs:
  - outputs/results_<model>_yolo.json              (from pipeline.py)
  - coco2017/annotations/instances_val2017.json    (object GT)

Reference captions are read from the results file (pipeline.py stores them),
so captions_val2017.json is optional. All metrics come from metrics.py.

Run:
    python evaluate_with_gt.py --results outputs/results_llava_yolo.json
"""

import json
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

import metrics as M
from metrics import canonicalize as canonicalize_to_coco

OUTPUT_DIR = Path("outputs")
COCO_DIR   = Path("coco2017")
INST_ANN   = COCO_DIR / "annotations" / "instances_val2017.json"
CAP_ANN    = COCO_DIR / "annotations" / "captions_val2017.json"


# -- Load COCO ground truth -----------------------------------------------------

def load_coco_gt(results: list[dict]):
    """Object GT from instances_val2017.json; caption GT from the results file
    (falls back to captions_val2017.json if a record has no stored captions)."""
    print("[*] Loading COCO instance annotations...")
    gt_objects = M.load_gt_objects(INST_ANN)
    gt_captions = M.gt_captions_from_results(results)
    missing = [M.coco_id(r) for r in results if M.coco_id(r) not in gt_captions]
    if missing and CAP_ANN.exists():
        with open(CAP_ANN, "r") as f:
            cap_data = json.load(f)
        want = set(missing)
        for ann in cap_data["annotations"]:
            if ann["image_id"] in want:
                gt_captions.setdefault(ann["image_id"], []).append(ann["caption"])
    print(f"[+] Loaded object GT for {len(gt_objects)} images, "
          f"reference captions for {len(gt_captions)} evaluated images.\n")
    return gt_objects, gt_captions


# -- Validation 1: YOLO detector quality ----------------------------------------

def validate_yolo(results: list[dict], gt_objects: dict) -> dict:
    """
    Compare YOLO detections against COCO ground-truth object annotations.

    For each image:
      - GT objects : set of COCO classes actually in the image
      - YOLO out   : set of COCO classes YOLO detected
      - Missed     : GT - YOLO   (YOLO recall failure)
      - Extra      : YOLO - GT   (YOLO hallucination / false positive)
      - Correct    : GT & YOLO
    """
    total_gt    = 0
    total_yolo  = 0
    total_tp    = 0
    total_miss  = 0
    total_extra = 0

    per_image = []

    for r in results:
        coco_id = M.coco_id(r)
        if coco_id not in gt_objects:
            continue

        gt_set   = gt_objects[coco_id]
        yolo_set = set()
        for label in r["detected_objects"]:
            label = label.lower()
            yolo_set.add(canonicalize_to_coco(label) or label)

        tp     = gt_set & yolo_set
        missed = gt_set - yolo_set
        extra  = yolo_set - gt_set

        total_gt    += len(gt_set)
        total_yolo  += len(yolo_set)
        total_tp    += len(tp)
        total_miss  += len(missed)
        total_extra += len(extra)

        per_image.append({
            "image_id": r["image_id"],
            "gt":       sorted(gt_set),
            "yolo":     sorted(yolo_set),
            "missed":   sorted(missed),
            "extra":    sorted(extra),
        })

    recall    = total_tp / total_gt     if total_gt    > 0 else 0
    precision = total_tp / total_yolo   if total_yolo  > 0 else 0

    return {
        "recall":      recall,
        "precision":   precision,
        "total_gt":    total_gt,
        "total_tp":    total_tp,
        "total_miss":  total_miss,
        "total_extra": total_extra,
        "per_image":   per_image,
    }


# -- Validation 2: True vs False hallucinations --------------------------------

def validate_pipeline_decisions(results: list[dict], gt_objects: dict) -> dict:
    """
    Use COCO ground truth to check whether each pipeline decision was correct.

    For each noun flagged as "hallucinated":
      - TRUE POSITIVE : noun maps to a COCO class NOT in GT -> correct flag
      - FALSE POSITIVE: noun maps to a COCO class that IS in GT -> pipeline was wrong
                         (usually because YOLO missed it)

    For each noun accepted as "confirmed":
      - TRUE NEGATIVE : noun maps to a COCO class in GT -> correct
      - FALSE NEGATIVE: noun maps to a COCO class NOT in GT -> pipeline missed a real hallucination
    """
    tp = fp = tn = fn = 0
    false_positives = []   # pipeline said hallucination, but GT says it's there
    false_negatives = []   # pipeline said confirmed, but GT says it's NOT there
    true_positives  = []   # correctly flagged hallucinations

    for r in results:
        coco_id = M.coco_id(r)
        if coco_id not in gt_objects:
            continue
        gt_set = gt_objects[coco_id]

        # Check hallucinated nouns
        for noun in r["hallucinated_nouns"]:
            coco_cat = canonicalize_to_coco(noun)
            if coco_cat is None:
                continue  # noun doesn't map to any COCO class — can't validate
            if coco_cat not in gt_set:
                tp += 1
                true_positives.append((r["image_id"], noun, coco_cat))
            else:
                fp += 1
                false_positives.append((r["image_id"], noun, coco_cat))

        # Check confirmed nouns
        for noun in r["confirmed_nouns"]:
            coco_cat = canonicalize_to_coco(noun)
            if coco_cat is None:
                continue
            if coco_cat in gt_set:
                tn += 1
            else:
                fn += 1
                false_negatives.append((r["image_id"], noun, coco_cat))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    return {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "precision": precision, "recall": recall, "f1": f1,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "true_positives":  true_positives,
    }


# -- Validation 3: CHAIR metric ----------------------------------------------------

def compute_chair(results: list[dict], gt_objects: dict) -> dict:
    """
    CHAIR_i / CHAIR_s over all 80 COCO classes (see metrics.chair), computed on
    the ORIGINAL caption (baseline) and the CORRECTED caption (after DGCV).
    """
    return {
        "before": M.chair_summary(M.chair(results, gt_objects, "original_caption")),
        "after":  M.chair_summary(M.chair(results, gt_objects, "corrected_caption")),
    }


# -- Validation 4-6: caption quality (official COCO caption toolkit) ---------------

def compute_caption_quality(results: list[dict], gt_captions: dict):
    """BLEU-4, METEOR and CIDEr-D via pycocoevalcap, before and after correction."""
    before = M.caption_metrics(results, "original_caption", gt_captions)
    after  = M.caption_metrics(results, "corrected_caption", gt_captions)

    def pack(key):
        return {"before": before[key], "after": after[key], "delta": after[key] - before[key]}

    cider = {"before": {"cider": before["CIDEr"]}, "after": {"cider": after["CIDEr"]},
             "delta": after["CIDEr"] - before["CIDEr"]}
    bleu = {"n": 4, **pack("BLEU-4")}
    meteor = pack("METEOR")
    return cider, bleu, meteor


# -- Reporting ------------------------------------------------------------------

def print_yolo_report(yolo_eval: dict):
    print(f"\n{'='*70}")
    print(f"  VALIDATION 1 — YOLO Detector Quality (vs COCO ground truth)")
    print(f"{'='*70}")
    print(f"  Total GT objects across all images : {yolo_eval['total_gt']}")
    print(f"  Correctly detected by YOLO (TP)    : {yolo_eval['total_tp']}")
    print(f"  Missed by YOLO (FN)                : {yolo_eval['total_miss']}")
    print(f"  Extra detections by YOLO (FP)      : {yolo_eval['total_extra']}")
    print(f"  YOLO Recall    : {yolo_eval['recall']*100:.1f}%")
    print(f"  YOLO Precision : {yolo_eval['precision']*100:.1f}%")
    print(f"\n  -> If recall is low, YOLO is the bottleneck (causes FALSE hallucination flags).")


def print_pipeline_report(eval_: dict):
    print(f"\n{'='*70}")
    print(f"  VALIDATION 2 — Pipeline Decision Quality (vs GT)")
    print(f"{'='*70}")
    print(f"  True  positives (correctly flagged hallucinations)  : {eval_['tp']}")
    print(f"  False positives (wrongly flagged real objects)      : {eval_['fp']}")
    print(f"  True  negatives (correctly confirmed real objects)  : {eval_['tn']}")
    print(f"  False negatives (missed real hallucinations)        : {eval_['fn']}")
    print(f"")
    print(f"  Pipeline Precision : {eval_['precision']*100:.1f}%   (of flagged, how many really WERE hallucinations)")
    print(f"  Pipeline Recall    : {eval_['recall']*100:.1f}%   (of real hallucinations, how many did we catch)")
    print(f"  Pipeline F1        : {eval_['f1']*100:.1f}%")

    if eval_["false_positives"]:
        print(f"\n  [Examples of false positives — pipeline wrongly flagged these]")
        for img_id, noun, cat in eval_["false_positives"][:5]:
            print(f"    * {img_id}: flagged '{noun}' (COCO class: {cat}) — but GT says it IS there")

    if eval_["false_negatives"]:
        print(f"\n  [Examples of false negatives — real hallucinations pipeline missed]")
        for img_id, noun, cat in eval_["false_negatives"][:5]:
            print(f"    * {img_id}: confirmed '{noun}' (COCO class: {cat}) — but GT says it is NOT there")


def print_chair_report(chair: dict):
    print(f"\n{'='*70}")
    print(f"  VALIDATION 3 — CHAIR Metric (standard hallucination metric)")
    print(f"{'='*70}")
    b, a = chair["before"], chair["after"]
    print(f"                       BEFORE DGCV     AFTER DGCV")
    print(f"  CHAIR_i (instance) : {b['CHAIR_i']*100:6.1f}%         {a['CHAIR_i']*100:6.1f}%    (lower is better)")
    print(f"  CHAIR_s (sentence) : {b['CHAIR_s']*100:6.1f}%         {a['CHAIR_s']*100:6.1f}%    (lower is better)")
    print(f"  Objects mentioned  : {b['mentioned']:6d}          {a['mentioned']:6d}")
    print(f"  Hallucinated       : {b['hallucinated']:6d}          {a['hallucinated']:6d}")
    imp_i = (b['CHAIR_i'] - a['CHAIR_i']) * 100
    imp_s = (b['CHAIR_s'] - a['CHAIR_s']) * 100
    print(f"\n  Improvement: CHAIR_i v {imp_i:.1f} pp,  CHAIR_s v {imp_s:.1f} pp")


def print_cider_report(cider: dict):
    print(f"\n{'='*70}")
    print(f"  VALIDATION 4 — CIDEr Metric (caption quality vs human references)")
    print(f"{'='*70}")
    b     = cider["before"]["cider"]
    a     = cider["after"]["cider"]
    delta = cider["delta"]
    direction = "^" if delta >= 0 else "v"
    print(f"                       BEFORE DGCV     AFTER DGCV")
    print(f"  CIDEr score        : {b:8.4f}        {a:8.4f}    (higher is better)")
    print(f"\n  Change: {direction} {abs(delta):.4f}")
    if delta >= 0:
        print(f"  -> Caption quality IMPROVED or held — pipeline is not hurting fluency.")
    else:
        print(f"  -> Caption quality dropped slightly — expected trade-off for removing hallucinations.")
        print(f"  -> This is acceptable as long as CHAIR improvement outweighs the CIDEr drop.")


def print_bleu_meteor_report(bleu: dict, meteor: dict):
    n = bleu["n"]
    print(f"\n{'='*70}")
    print(f"  VALIDATION 5 & 6 — BLEU-{n} and METEOR (caption quality)")
    print(f"{'='*70}")
    print(f"                       BEFORE DGCV     AFTER DGCV")
    print(f"  BLEU-{n}             : {bleu['before']:8.4f}        {bleu['after']:8.4f}    (higher is better)")
    print(f"  METEOR              : {meteor['before']:8.4f}        {meteor['after']:8.4f}    (higher is better)")
    bleu_dir   = "^" if bleu["delta"]   >= 0 else "v"
    meteor_dir = "^" if meteor["delta"] >= 0 else "v"
    print(f"\n  BLEU-{n} change  : {bleu_dir} {abs(bleu['delta']):.4f}")
    print(f"  METEOR change   : {meteor_dir} {abs(meteor['delta']):.4f}")


# -- Visualization --------------------------------------------------------------

def plot_gt_validation(yolo_eval: dict, pipeline_eval: dict, chair: dict,
                       cider: dict, bleu: dict, meteor: dict,
                       fig_name: str = "gt_validation.png"):
    fig, axes = plt.subplots(1, 5, figsize=(25, 5))
    fig.patch.set_facecolor("#F9F9F9")
    fig.suptitle("Ground Truth Validation — DGCV Pipeline",
                 fontsize=13, fontweight="bold", y=1.02)

    # -- Panel 1: YOLO quality --
    ax = axes[0]
    ax.set_facecolor("#F9F9F9")
    labels = ["Correct\n(TP)", "Missed\n(FN)", "Extra\n(FP)"]
    vals   = [yolo_eval["total_tp"], yolo_eval["total_miss"], yolo_eval["total_extra"]]
    colors = ["#27AE60", "#E74C3C", "#E67E22"]
    bars = ax.bar(labels, vals, color=colors, edgecolor="white", linewidth=1.5)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, v + 0.5, str(v),
                ha="center", fontsize=10, fontweight="bold")
    ax.set_title(f"YOLO vs COCO GT\nRecall={yolo_eval['recall']*100:.1f}%  Prec={yolo_eval['precision']*100:.1f}%",
                 fontsize=10, fontweight="bold")
    ax.set_ylabel("Object count")
    ax.spines[["top", "right"]].set_visible(False)

    # -- Panel 2: Pipeline decision quality --
    ax = axes[1]
    ax.set_facecolor("#F9F9F9")
    labels = ["TP", "FP", "TN", "FN"]
    vals   = [pipeline_eval["tp"], pipeline_eval["fp"],
              pipeline_eval["tn"], pipeline_eval["fn"]]
    colors = ["#27AE60", "#E74C3C", "#2ECC71", "#C0392B"]
    bars = ax.bar(labels, vals, color=colors, edgecolor="white", linewidth=1.5)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, v + 0.2, str(v),
                ha="center", fontsize=10, fontweight="bold")
    ax.set_title(f"Pipeline Decisions vs GT\nF1 = {pipeline_eval['f1']*100:.1f}%",
                 fontsize=10, fontweight="bold")
    ax.set_ylabel("Decision count")
    ax.spines[["top", "right"]].set_visible(False)

    # -- Panel 3: CHAIR before/after --
    ax = axes[2]
    ax.set_facecolor("#F9F9F9")
    x = np.arange(2)
    width = 0.35
    before_c = [chair["before"]["CHAIR_i"]*100, chair["before"]["CHAIR_s"]*100]
    after_c  = [chair["after"]["CHAIR_i"]*100,  chair["after"]["CHAIR_s"]*100]
    ax.bar(x - width/2, before_c, width, color="#E74C3C", label="Before DGCV", edgecolor="white")
    ax.bar(x + width/2, after_c,  width, color="#27AE60", label="After DGCV",  edgecolor="white")
    for i, (b, a) in enumerate(zip(before_c, after_c)):
        ax.text(i - width/2, b + 0.5, f"{b:.1f}%", ha="center", fontsize=9, fontweight="bold")
        ax.text(i + width/2, a + 0.5, f"{a:.1f}%", ha="center", fontsize=9, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(["CHAIR_i", "CHAIR_s"])
    ax.set_ylabel("Score (%)")
    ax.set_title("CHAIR Metric\n(lower is better)", fontsize=10, fontweight="bold")
    ax.legend(fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)

    # -- Panel 4: CIDEr before/after --
    ax = axes[3]
    ax.set_facecolor("#F9F9F9")
    b_cider = cider["before"]["cider"]
    a_cider = cider["after"]["cider"]
    bar_colors = ["#E74C3C", "#27AE60"]
    bars = ax.bar(["Before DGCV", "After DGCV"], [b_cider, a_cider],
                  color=bar_colors, edgecolor="white", linewidth=1.5, width=0.4)
    for bar, v in zip(bars, [b_cider, a_cider]):
        ax.text(bar.get_x() + bar.get_width()/2, v + 0.005,
                f"{v:.4f}", ha="center", fontsize=10, fontweight="bold")
    # Draw a line connecting the two bars to show direction
    ax.plot([0, 1], [b_cider, a_cider], color="#2C3E50", linestyle="--",
            linewidth=1.5, alpha=0.5, zorder=5)
    delta = cider["delta"]
    delta_str = f"{'^' if delta >= 0 else 'v'} {abs(delta):.4f}"
    ax.text(0.5, max(b_cider, a_cider) * 1.05, delta_str,
            ha="center", fontsize=10, color="#27AE60" if delta >= 0 else "#E74C3C",
            fontweight="bold", transform=ax.transData)
    ax.set_ylabel("CIDEr Score")
    ax.set_title("CIDEr Metric\n(higher is better)", fontsize=10, fontweight="bold")
    ax.set_ylim(0, max(b_cider, a_cider) * 1.25)
    ax.spines[["top", "right"]].set_visible(False)

    # -- Panel 5: BLEU-4 and METEOR before/after --
    ax = axes[4]
    ax.set_facecolor("#F9F9F9")
    x      = np.arange(2)
    width  = 0.3
    b_bleu = [bleu["before"], bleu["after"]]
    b_met  = [meteor["before"], meteor["after"]]
    ax.bar(x - width/2, b_bleu, width, color="#9B59B6", label=f"BLEU-{bleu['n']}", edgecolor="white")
    ax.bar(x + width/2, b_met,  width, color="#1ABC9C", label="METEOR",            edgecolor="white")
    for i, (bv, mv) in enumerate(zip(b_bleu, b_met)):
        ax.text(i - width/2, bv + 0.002, f"{bv:.3f}", ha="center", fontsize=8, fontweight="bold")
        ax.text(i + width/2, mv + 0.002, f"{mv:.3f}", ha="center", fontsize=8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(["Before DGCV", "After DGCV"])
    ax.set_ylabel("Score")
    ax.set_title(f"BLEU-{bleu['n']} & METEOR\n(higher is better)", fontsize=10, fontweight="bold")
    ax.legend(fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    out = OUTPUT_DIR / fig_name
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"\n[+] GT validation figure saved: {out}")


# -- Main -----------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Validate DGCV pipeline against COCO ground truth.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--results", default="outputs/results_llava.json",
                        help="Path to results JSON from pipeline.py")
    parser.add_argument("--coco-dir", type=Path, default=Path("coco2017"),
                        help="Root path of COCO 2017 dataset")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"),
                        help="Directory to save validation figures and report JSON")
    parser.add_argument("--report-name", default="gt_validation_report.json",
                        help="Filename for the validation report JSON")
    parser.add_argument("--figure-name", default="gt_validation.png",
                        help="Filename for the validation figure")
    args = parser.parse_args()

    # Apply args to globals
    global OUTPUT_DIR, INST_ANN, CAP_ANN
    OUTPUT_DIR = args.output_dir
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Resolve COCO annotation paths (handle both /coco2017/annotations/... layouts)
    inst_path = args.coco_dir / "annotations" / "instances_val2017.json"
    cap_path  = args.coco_dir / "annotations" / "captions_val2017.json"
    INST_ANN  = inst_path
    CAP_ANN   = cap_path

    # Validation
    results_path = Path(args.results)
    if not results_path.exists():
        print(f"[!] Results file not found: {results_path}")
        print(f"    Run pipeline.py first to generate it.")
        return
    if not INST_ANN.exists():
        print(f"[!] COCO instance annotations not found: {INST_ANN}")
        return

    print(f"[*] Loading results from {results_path}...")
    with open(results_path, "r") as f:
        results = json.load(f)
    print(f"[+] Loaded {len(results)} pipeline results.\n")

    gt_objects, gt_captions = load_coco_gt(results)

    yolo_eval     = validate_yolo(results, gt_objects)
    pipeline_eval = validate_pipeline_decisions(results, gt_objects)
    chair         = compute_chair(results, gt_objects)
    cider, bleu, meteor = compute_caption_quality(results, gt_captions)

    print_yolo_report(yolo_eval)
    print_pipeline_report(pipeline_eval)
    print_chair_report(chair)
    print_cider_report(cider)
    print_bleu_meteor_report(bleu, meteor)

    plot_gt_validation(yolo_eval, pipeline_eval, chair, cider, bleu, meteor,
                       fig_name=args.figure_name)

    full_report = {
        "source_results":     results_path.as_posix(),
        "n_images":           len(results),
        "chair_vocabulary":   "all 80 MS-COCO classes (metrics.py)",
        "yolo_quality":       {k: v for k, v in yolo_eval.items() if k != "per_image"},
        "pipeline_decisions": {k: v for k, v in pipeline_eval.items()
                               if k not in ("false_positives", "false_negatives", "true_positives")},
        "chair_metric":       chair,
        "cider_metric": {
            "before": cider["before"]["cider"],
            "after":  cider["after"]["cider"],
            "delta":  cider["delta"],
            "implementation": "pycocoevalcap CIDEr-D",
        },
        "bleu_metric": {
            "n":      bleu["n"],
            "before": bleu["before"],
            "after":  bleu["after"],
            "delta":  bleu["delta"],
        },
        "meteor_metric": {
            "before": meteor["before"],
            "after":  meteor["after"],
            "delta":  meteor["delta"],
        },
    }
    out_json = OUTPUT_DIR / args.report_name
    with open(out_json, "w") as f:
        json.dump(full_report, f, indent=2)
    print(f"[+] Numeric report saved: {out_json}")


if __name__ == "__main__":
    main()