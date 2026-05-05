"""
ablation.py
-----------
Runs the DGCV pipeline across multiple confidence thresholds and/or
detector configurations, then prints a consolidated results table.

Usage:
    # Threshold ablation only (YOLOv10m):
    python ablation.py

    # Threshold ablation with RT-DETR as ensemble detector:
    python ablation.py --detector rtdetr

    # Both detectors compared at a single threshold:
    python ablation.py --mode detector_compare --conf 0.20

Outputs:
    outputs/ablation_threshold.png   — trade-off curve (CHAIR vs CIDEr)
    outputs/ablation_results.json    — all raw numbers
"""

import argparse
import json
import math
import re
import random
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path
from collections import defaultdict

# ── Re-use everything from pipeline.py ────────────────────────────────────────
from pipeline import (
    load_llava, load_instructblip, load_vlm, load_spacy, load_yolo, load_rtdetr,
    load_image_from_path, sample_coco_images,
    generate_caption, extract_object_nouns,
    correct_caption, cross_validate,
    COCO_DIR, OUTPUT_DIR, NUM_SAMPLES, RANDOM_SEED,
    LLAVA_MODEL_ID, INSTRUCTBLIP_MODEL_ID, YOLO_MODEL_ID, RTDETR_MODEL_ID,
    _detect_yolo, _detect_rtdetr,
)

COCO_ANN_FILE = COCO_DIR / "annotations" / "instances_val2017.json"
CAP_ANN_FILE  = COCO_DIR / "annotations" / "captions_val2017.json"

# Ablation thresholds to sweep
THRESHOLDS = [0.10, 0.15, 0.20, 0.30, 0.40, 0.50]


def detect_with_yolo(image, yolo_model, conf):
    return _detect_yolo(image, yolo_model, conf)


def detect_with_rtdetr(image, rtdetr_model, rtdetr_proc, conf):
    return _detect_rtdetr(image, rtdetr_model, rtdetr_proc, conf)


def detect_ensemble(image, yolo_model, rtdetr_model, rtdetr_proc, conf):
    y = _detect_yolo(image, yolo_model, conf)
    r = _detect_rtdetr(image, rtdetr_model, rtdetr_proc, conf)
    return {"labels": y["labels"]+r["labels"],
            "boxes":  y["boxes"] +r["boxes"],
            "scores": y["scores"]+r["scores"]}


def detect_ensemble(image, yolo_model, rtdetr_model, rtdetr_proc, conf: float) -> dict:
    """
    Merge detections from YOLOv10 and RT-DETR.
    Labels are unioned — if either detector sees an object, it counts.
    This increases recall at the cost of slightly more false positives.
    """
    yolo_det   = detect_with_yolo(image, yolo_model, conf)
    rtdetr_det = detect_with_rtdetr(image, rtdetr_model, rtdetr_proc, conf)

    merged_labels = yolo_det["labels"] + rtdetr_det["labels"]
    merged_boxes  = yolo_det["boxes"]  + rtdetr_det["boxes"]
    merged_scores = yolo_det["scores"] + rtdetr_det["scores"]

    return {"labels": merged_labels, "boxes": merged_boxes, "scores": merged_scores}


# ── COCO GT loader (minimal, standalone) ──────────────────────────────────────

def load_gt():
    with open(COCO_ANN_FILE) as f:
        inst = json.load(f)
    cats = {c["id"]: c["name"].lower() for c in inst["categories"]}
    gt_objects = defaultdict(set)
    for ann in inst["annotations"]:
        gt_objects[ann["image_id"]].add(cats[ann["category_id"]])

    with open(CAP_ANN_FILE) as f:
        cap = json.load(f)
    gt_captions = defaultdict(list)
    for ann in cap["annotations"]:
        gt_captions[ann["image_id"]].append(ann["caption"])

    return dict(gt_objects), dict(gt_captions)


# ── Metrics (standalone, no dependency on evaluate_with_gt.py) ────────────────

COCO_SYNONYMS = {
    "person":       {"person","man","woman","boy","girl","child","people","player","rider","athlete","pedestrian","kid","adult"},
    "bicycle":      {"bicycle","bike","cycle"},
    "car":          {"car","vehicle","automobile","sedan"},
    "motorcycle":   {"motorcycle","motorbike","scooter"},
    "airplane":     {"airplane","plane","aircraft","jet"},
    "bus":          {"bus"}, "train": {"train","locomotive"},
    "truck":        {"truck","lorry","pickup"},
    "boat":         {"boat","ship","vessel"},
    "couch":        {"couch","sofa","settee"},
    "tv":           {"tv","television","monitor","screen"},
    "cell phone":   {"cell phone","phone","smartphone","mobile"},
    "dining table": {"dining table","table","desk"},
    "potted plant": {"potted plant","plant","flower","pot"},
    "hot dog":      {"hot dog","hotdog","sausage"},
    "sports ball":  {"sports ball","ball","football","basketball","soccer ball"},
    "tennis racket":{"tennis racket","racket"},
}

def _canonicalize(noun: str) -> str | None:
    noun = noun.lower().strip()
    for cat, syns in COCO_SYNONYMS.items():
        if noun == cat or noun in syns:
            return cat
    return None


def compute_chair(results: list[dict], gt_objects: dict, caption_field: str) -> dict:
    total_mentioned = total_halluc = sentences = halluc_sentences = 0
    for r in results:
        coco_id = int(r["image_id"].split("_")[-1])
        if coco_id not in gt_objects:
            continue
        gt_set = gt_objects[coco_id]
        words  = re.findall(r"\b[a-z]+\b", r[caption_field].lower())
        mentioned = set()
        for w in words:
            cat = _canonicalize(w)
            if cat:
                mentioned.add(cat)
        if not mentioned:
            continue
        sentences += 1
        halluc = mentioned - gt_set
        total_mentioned += len(mentioned)
        total_halluc    += len(halluc)
        if halluc:
            halluc_sentences += 1
    return {
        "CHAIR_i": total_halluc / total_mentioned if total_mentioned else 0,
        "CHAIR_s": halluc_sentences / sentences   if sentences       else 0,
        "mentioned":  total_mentioned,
        "hallucinated": total_halluc,
    }


def _tokenize(text: str) -> list[str]:
    return re.sub(r"[^a-z0-9\s]", "", text.lower()).split()

def _get_ngrams(tokens, n):
    ng = defaultdict(int)
    for i in range(len(tokens) - n + 1):
        ng[tuple(tokens[i:i+n])] += 1
    return ng

def _doc_freq(all_tok, n_max=4):
    df = {n: defaultdict(int) for n in range(1, n_max+1)}
    for toks in all_tok:
        for n in range(1, n_max+1):
            for ng in set(_get_ngrams(toks, n).keys()):
                df[n][ng] += 1
    return df

def _cider_score(hyp_toks, refs_toks, df, num_docs, n_max=4):
    if not hyp_toks or not refs_toks:
        return 0.0
    total = 0.0
    for n in range(1, n_max+1):
        hyp_ng  = _get_ngrams(hyp_toks, n)
        refs_ng = [_get_ngrams(r, n) for r in refs_toks]
        df_n    = df.get(n, {})
        def idf(ng): return math.log((num_docs+1)/(df_n.get(ng,0)+1))
        clipped = {ng: min(cnt, max((r.get(ng,0) for r in refs_ng), default=0))
                   for ng, cnt in hyp_ng.items()}
        def wvec(d): return {ng: cnt*idf(ng) for ng,cnt in d.items()}
        def norm(v): s=sum(x*x for x in v.values()); return math.sqrt(s) if s else 0
        hv = wvec(clipped); hn = norm(hv)
        n_score = 0.0
        for i, rtoks in enumerate(refs_toks):
            rv = wvec(_get_ngrams(rtoks, n)); rn = norm(rv)
            if hn == 0 or rn == 0: continue
            dot = sum(hv.get(ng,0)*w for ng,w in rv.items())
            n_score += dot/(hn*rn)
        if refs_toks: n_score /= len(refs_toks)
        total += n_score
    return (10.0/n_max)*total

def compute_cider(results, gt_captions, caption_field):
    all_ref_toks = [_tokenize(ref)
                    for refs in gt_captions.values()
                    for ref in refs]
    df = _doc_freq(all_ref_toks)
    num_docs = len(all_ref_toks)
    scores = []
    for r in results:
        coco_id = int(r["image_id"].split("_")[-1])
        if coco_id not in gt_captions: continue
        refs_toks = [_tokenize(ref) for ref in gt_captions[coco_id]]
        hyp_toks  = _tokenize(r[caption_field])
        scores.append(_cider_score(hyp_toks, refs_toks, df, num_docs))
    return float(np.mean(scores)) if scores else 0.0


# ── Single ablation run ────────────────────────────────────────────────────────

def run_one_config(
    samples, images, models, gt_objects, gt_captions,
    conf: float, detector_mode: str,
) -> dict:
    """
    Run the full DGCV pipeline for a given confidence threshold and detector,
    return aggregated metrics (no figures saved — speed).
    """
    results = []

    yolo      = models["yolo"]
    rtdetr    = models.get("rtdetr")
    rtdetr_proc = models.get("rtdetr_proc")
    llava_model = models["llava_model"]
    llava_proc  = models["llava_processor"]
    nlp         = models["nlp"]

    for sample, image in zip(samples, images):
        caption = generate_caption(image, llava_model, llava_proc)
        nouns   = extract_object_nouns(caption, nlp)

        if detector_mode == "yolo":
            detection = detect_with_yolo(image, yolo, conf)
        elif detector_mode == "rtdetr":
            detection = detect_with_rtdetr(image, rtdetr, rtdetr_proc, conf)
        else:  # ensemble
            detection = detect_ensemble(image, yolo, rtdetr, rtdetr_proc, conf)

        validation = cross_validate(nouns, detection["labels"])

        if validation["hallucinated"]:
            corrected = correct_caption(
                image, caption, validation["hallucinated"], llava_model, llava_proc
            )
        else:
            corrected = caption

        results.append({
            "image_id":           sample["id"],
            "original_caption":   caption,
            "corrected_caption":  corrected,
            "hallucinated_nouns": validation["hallucinated"],
            "confirmed_nouns":    validation["confirmed"],
            "non_detectable_nouns": validation["non_detectable"],
        })

    chair_before = compute_chair(results, gt_objects, "original_caption")
    chair_after  = compute_chair(results, gt_objects, "corrected_caption")
    cider_before = compute_cider(results, gt_captions, "original_caption")
    cider_after  = compute_cider(results, gt_captions, "corrected_caption")

    total_hall  = sum(len(r["hallucinated_nouns"]) for r in results)
    total_conf  = sum(len(r["confirmed_nouns"])    for r in results)
    total_det   = total_hall + total_conf
    hall_rate   = total_hall / total_det * 100 if total_det else 0

    obj_mentioned_before = chair_before["mentioned"]
    obj_mentioned_after  = chair_after["mentioned"]

    return {
        "conf":                  conf,
        "detector":              detector_mode,
        "hall_rate_detectable":  hall_rate,
        "CHAIR_i_before":        chair_before["CHAIR_i"] * 100,
        "CHAIR_i_after":         chair_after["CHAIR_i"]  * 100,
        "CHAIR_s_before":        chair_before["CHAIR_s"] * 100,
        "CHAIR_s_after":         chair_after["CHAIR_s"]  * 100,
        "CHAIR_i_reduction":     (chair_before["CHAIR_i"] - chair_after["CHAIR_i"]) * 100,
        "CIDEr_before":          cider_before,
        "CIDEr_after":           cider_after,
        "CIDEr_delta":           cider_after - cider_before,
        "obj_mentioned_before":  obj_mentioned_before,
        "obj_mentioned_after":   obj_mentioned_after,
        "total_hallucinations":  total_hall,
    }


# ── Reporting ──────────────────────────────────────────────────────────────────

def print_ablation_table(rows: list[dict]):
    """Print a compact comparison table."""
    col_w = [10, 10, 14, 14, 14, 12, 12, 10]
    headers = ["Conf", "Detector", "CHAIR_i Bef", "CHAIR_i Aft",
               "CHAIR_i Δ", "CIDEr Bef", "CIDEr Aft", "Obj Men"]
    sep = "+" + "+".join("-"*w for w in col_w) + "+"
    fmt = "|" + "|".join(f"{{:<{w}}}" for w in col_w) + "|"

    print(f"\n{'='*92}")
    print("  ABLATION RESULTS")
    print(f"{'='*92}")
    print(sep)
    print(fmt.format(*headers))
    print(sep)

    for r in rows:
        print(fmt.format(
            f"{r['conf']:.2f}",
            r["detector"],
            f"{r['CHAIR_i_before']:.1f}%",
            f"{r['CHAIR_i_after']:.1f}%",
            f"↓{r['CHAIR_i_reduction']:.1f}pp",
            f"{r['CIDEr_before']:.4f}",
            f"{r['CIDEr_after']:.4f}",
            f"{r['obj_mentioned_after']}",
        ))

    print(sep)
    print(f"\n  Obj Men = objects mentioned in corrected captions (higher = less info lost)")
    print(f"  CHAIR_i Δ = reduction in hallucination rate (higher = better)")
    print(f"  CIDEr = caption quality vs human refs, no length penalty (higher = better)")


def plot_ablation(rows: list[dict], mode: str):
    colors = {"yolo": "#E74C3C", "rtdetr": "#3498DB", "ensemble": "#27AE60"}

    if mode == "threshold":
        # ── Threshold sweep: x-axis = confidence, one line per detector ──
        detectors = list(dict.fromkeys(r["detector"] for r in rows))

        fig, axes = plt.subplots(1, 3, figsize=(16, 5))
        fig.patch.set_facecolor("#F9F9F9")
        fig.suptitle("Threshold Ablation — Confidence vs Metrics",
                     fontsize=13, fontweight="bold")

        for det in detectors:
            det_rows = sorted([r for r in rows if r["detector"] == det],
                              key=lambda r: r["conf"])
            confs = [r["conf"] for r in det_rows]
            color = colors.get(det, "gray")

            axes[0].plot(confs, [r["CHAIR_i_before"] for r in det_rows],
                         "o--", color=color, alpha=0.4, label=f"{det} before")
            axes[0].plot(confs, [r["CHAIR_i_after"]  for r in det_rows],
                         "o-",  color=color, linewidth=2, label=f"{det} after")

            axes[1].plot(confs, [r["CHAIR_i_reduction"] for r in det_rows],
                         "o-", color=color, linewidth=2, label=det)

            axes[2].plot(confs, [r["CIDEr_after"] for r in det_rows],
                         "o-", color=color, linewidth=2, label=f"{det} CIDEr")
            ax2 = axes[2].twinx()
            ax2.plot(confs, [r["obj_mentioned_after"] for r in det_rows],
                     "s--", color=color, linewidth=1.5, alpha=0.5,
                     label=f"{det} obj")

        for ax, title, ylabel in zip(
            axes,
            ["CHAIR_i Before vs After", "Hallucination Reduction vs Threshold",
             "Caption Quality vs Objects Mentioned"],
            ["CHAIR_i (%)", "CHAIR_i Reduction (pp)", "CIDEr (after)"],
        ):
            ax.set_facecolor("#F9F9F9")
            ax.set_xlabel("Confidence Threshold")
            ax.set_ylabel(ylabel)
            ax.set_title(title, fontweight="bold", fontsize=10)
            ax.legend(fontsize=7)
            ax.spines[["top", "right"]].set_visible(False)

        out_name = "ablation_threshold.png"

    else:
        # ── Detector compare: x-axis = detector name, grouped bars ──
        conf_val  = rows[0]["conf"]
        detectors = [r["detector"] for r in rows]
        x         = np.arange(len(detectors))
        w         = 0.3

        fig, axes = plt.subplots(1, 3, figsize=(16, 5))
        fig.patch.set_facecolor("#F9F9F9")
        fig.suptitle(f"Detector Comparison (conf={conf_val:.2f})",
                     fontsize=13, fontweight="bold")

        # Panel 1: CHAIR_i before vs after per detector
        ax = axes[0]
        ax.set_facecolor("#F9F9F9")
        b_before = [r["CHAIR_i_before"] for r in rows]
        b_after  = [r["CHAIR_i_after"]  for r in rows]
        bars1 = ax.bar(x - w/2, b_before, w, label="Before DGCV",
                       color="#E74C3C", edgecolor="white")
        bars2 = ax.bar(x + w/2, b_after,  w, label="After DGCV",
                       color="#27AE60", edgecolor="white")
        for bar, v in list(zip(bars1, b_before)) + list(zip(bars2, b_after)):
            ax.text(bar.get_x()+bar.get_width()/2, v+0.3,
                    f"{v:.1f}%", ha="center", fontsize=8, fontweight="bold")
        ax.set_xticks(x); ax.set_xticklabels(detectors)
        ax.set_ylabel("CHAIR_i (%)"); ax.set_title("CHAIR_i: Before vs After",
                                                    fontweight="bold", fontsize=10)
        ax.legend(fontsize=9); ax.spines[["top", "right"]].set_visible(False)

        # Panel 2: CHAIR_i reduction per detector
        ax = axes[1]
        ax.set_facecolor("#F9F9F9")
        reductions = [r["CHAIR_i_reduction"] for r in rows]
        bar_colors = [colors.get(d, "gray") for d in detectors]
        bars = ax.bar(x, reductions, color=bar_colors, edgecolor="white", linewidth=1.5)
        for bar, v in zip(bars, reductions):
            ax.text(bar.get_x()+bar.get_width()/2, v+0.2,
                    f"↓{v:.1f}pp", ha="center", fontsize=9, fontweight="bold")
        ax.set_xticks(x); ax.set_xticklabels(detectors)
        ax.set_ylabel("CHAIR_i Reduction (pp)")
        ax.set_title("Hallucination Reduction by Detector",
                     fontweight="bold", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)

        # Panel 3: CIDEr after + obj mentioned per detector
        ax  = axes[2]
        ax2 = ax.twinx()
        ax.set_facecolor("#F9F9F9")
        ciders   = [r["CIDEr_after"]          for r in rows]
        obj_mens = [r["obj_mentioned_after"]   for r in rows]
        bars_c = ax.bar(x - w/2, ciders,   w, label="CIDEr (after)",
                        color="#9B59B6", edgecolor="white")
        bars_o = ax2.bar(x + w/2, obj_mens, w, label="Obj Mentioned",
                         color="#F39C12", edgecolor="white", alpha=0.8)
        for bar, v in zip(bars_c, ciders):
            ax.text(bar.get_x()+bar.get_width()/2, v+0.01,
                    f"{v:.3f}", ha="center", fontsize=8, fontweight="bold")
        for bar, v in zip(bars_o, obj_mens):
            ax2.text(bar.get_x()+bar.get_width()/2, v+0.3,
                     str(v), ha="center", fontsize=8, fontweight="bold")
        ax.set_xticks(x); ax.set_xticklabels(detectors)
        ax.set_ylabel("CIDEr (after)", color="#9B59B6")
        ax2.set_ylabel("Objects Mentioned (after)", color="#F39C12")
        ax.set_title("Caption Quality vs Objects Mentioned",
                     fontweight="bold", fontsize=10)
        lines = [plt.Rectangle((0,0),1,1, color="#9B59B6"),
                 plt.Rectangle((0,0),1,1, color="#F39C12", alpha=0.8)]
        ax.legend(lines, ["CIDEr (after)", "Obj Mentioned"], fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)

        out_name = "ablation_detector_compare.png"

    plt.tight_layout()
    out = OUTPUT_DIR / out_name
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"\n[+] Ablation figure saved: {out}")


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    global COCO_DIR, COCO_ANN_FILE, CAP_ANN_FILE, OUTPUT_DIR
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--mode", choices=["threshold", "detector_compare"],
                        default="threshold",
                        help="'threshold' sweeps confs for one detector; "
                             "'detector_compare' compares detectors at one conf")
    parser.add_argument("--model", choices=["llava", "instructblip"], default="llava",
                        help="VLM to use for caption generation")
    parser.add_argument("--detector", choices=["yolo", "rtdetr", "ensemble"],
                        default="yolo",
                        help="Detector to use (for threshold mode)")
    parser.add_argument("--conf", type=float, default=0.20,
                        help="Confidence threshold (for detector_compare mode)")
    parser.add_argument("--samples", type=int, default=NUM_SAMPLES,
                        help="Number of COCO images to sample")
    parser.add_argument("--yolo-model", default=YOLO_MODEL_ID,
                        help="YOLO weights file")
    parser.add_argument("--coco-dir", type=Path, default=COCO_DIR,
                        help="Root COCO dataset directory")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR,
                        help="Directory for output files")
    args = parser.parse_args()

    # Apply path overrides
    
    COCO_DIR      = args.coco_dir
    COCO_ANN_FILE = COCO_DIR / "annotations" / "instances_val2017.json"
    CAP_ANN_FILE  = COCO_DIR / "annotations" / "captions_val2017.json"
    OUTPUT_DIR    = args.output_dir
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("[*] Loading models...")
    vlm_model, vlm_processor = load_vlm(args.model)
    yolo_model = load_yolo(args.yolo_model)
    nlp        = load_spacy()

    ablation_models = {
        "vlm_model":      vlm_model,
        "vlm_processor":  vlm_processor,
        "yolo":           yolo_model,
        "nlp":            nlp,
        "model_name":     args.model,
    }

    use_rtdetr = args.detector in ("rtdetr", "ensemble") or args.mode == "detector_compare"
    if use_rtdetr:
        rtdetr_model, rtdetr_proc = load_rtdetr()
        ablation_models["rtdetr"]      = rtdetr_model
        ablation_models["rtdetr_proc"] = rtdetr_proc

    print("[*] Loading COCO ground truth...")
    gt_objects, gt_captions = load_gt()

    print("[*] Sampling COCO images...")
    samples = sample_coco_images(num_samples=args.samples, seed=RANDOM_SEED)
    images  = [load_image_from_path(s["path"]) for s in samples]

    # ── Build run list ──
    if args.mode == "threshold":
        run_list = [(conf, args.detector) for conf in THRESHOLDS]
    else:  # detector_compare
        run_list = [(args.conf, det) for det in ["yolo", "rtdetr", "ensemble"]]

    # Pre-generate captions once — reused across all configs
    print("[*] Pre-generating captions (done once for all configs)...")
    captions = []
    for image in images:
        cap = generate_caption(image, vlm_model, vlm_processor, args.model)
        captions.append(cap)
    print(f"[+] {len(captions)} captions generated.\n")

    rows = []
    for conf, det in run_list:
        print(f"\n{'─'*60}")
        print(f"  Running: model={args.model}, detector={det}, conf={conf:.2f}")
        print(f"{'─'*60}")

        results = []
        for sample, image, caption in zip(samples, images, captions):
            nouns = extract_object_nouns(caption, nlp)

            if det == "yolo":
                detection = detect_with_yolo(image, yolo_model, conf)
            elif det == "rtdetr":
                detection = detect_with_rtdetr(
                    image, ablation_models["rtdetr"], ablation_models["rtdetr_proc"], conf)
            else:
                detection = detect_ensemble(
                    image, yolo_model, ablation_models["rtdetr"], ablation_models["rtdetr_proc"], conf)

            validation = cross_validate(nouns, detection["labels"])

            corrected = (
                correct_caption(image, caption, validation["hallucinated"],
                                vlm_model, vlm_processor, args.model)
                if validation["hallucinated"] else caption
            )

            results.append({
                "image_id":             sample["id"],
                "original_caption":     caption,
                "corrected_caption":    corrected,
                "hallucinated_nouns":   validation["hallucinated"],
                "confirmed_nouns":      validation["confirmed"],
                "non_detectable_nouns": validation["non_detectable"],
            })

        chair_before = compute_chair(results, gt_objects, "original_caption")
        chair_after  = compute_chair(results, gt_objects, "corrected_caption")
        cider_before = compute_cider(results, gt_captions, "original_caption")
        cider_after  = compute_cider(results, gt_captions, "corrected_caption")

        total_hall = sum(len(r["hallucinated_nouns"]) for r in results)
        total_conf = sum(len(r["confirmed_nouns"])    for r in results)
        total_det  = total_hall + total_conf

        row = {
            "conf":                 conf,
            "detector":             det,
            "hall_rate_detectable": total_hall / total_det * 100 if total_det else 0,
            "CHAIR_i_before":       chair_before["CHAIR_i"] * 100,
            "CHAIR_i_after":        chair_after["CHAIR_i"]  * 100,
            "CHAIR_s_before":       chair_before["CHAIR_s"] * 100,
            "CHAIR_s_after":        chair_after["CHAIR_s"]  * 100,
            "CHAIR_i_reduction":    (chair_before["CHAIR_i"] - chair_after["CHAIR_i"]) * 100,
            "CIDEr_before":         cider_before,
            "CIDEr_after":          cider_after,
            "CIDEr_delta":          cider_after - cider_before,
            "obj_mentioned_before": chair_before["mentioned"],
            "obj_mentioned_after":  chair_after["mentioned"],
            "total_hallucinations": total_hall,
        }
        rows.append(row)

        print(f"  CHAIR_i: {row['CHAIR_i_before']:.1f}% → {row['CHAIR_i_after']:.1f}%"
              f"  (↓{row['CHAIR_i_reduction']:.1f} pp)")
        print(f"  CIDEr  : {row['CIDEr_before']:.4f} → {row['CIDEr_after']:.4f}")
        print(f"  Obj mentioned (after): {row['obj_mentioned_after']}")

    print_ablation_table(rows)
    plot_ablation(rows, args.mode)

    json_name = ("ablation_threshold.json" if args.mode == "threshold"
                 else "ablation_detector_compare.json")
    out_json = OUTPUT_DIR / json_name
    with open(out_json, "w") as f:
        json.dump(rows, f, indent=2)
    print(f"[+] Raw results saved: {out_json}")


if __name__ == "__main__":
    main()