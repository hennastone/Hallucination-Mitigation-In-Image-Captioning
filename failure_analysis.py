"""
failure_analysis.py
-------------------
Categorizes pipeline errors using COCO ground truth.

For each pipeline decision, identifies:
  - WHICH nouns/categories are most often falsely flagged
  - WHICH images cause errors (single failures vs systematic)
  - WHICH tools (YOLO, synonym map, WordNet) introduced the error

Outputs:
  outputs/failure_analysis.png
  outputs/failure_analysis.json

Usage:
    python failure_analysis.py \
        --results outputs/results_llava_yolo.json \
        --coco-dir coco2017
"""

import json
import re
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from collections import defaultdict, Counter


# -- Same COCO synonym map as the pipeline --------------------------------------
COCO_SYNONYMS = {
    "person":       {"person","man","woman","boy","girl","child","people","player",
                     "rider","athlete","pedestrian","kid","adult"},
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


def _canonicalize(noun):
    n = noun.lower().strip()
    for cat, syns in COCO_SYNONYMS.items():
        if n == cat or n in syns:
            return cat
    return None


def load_gt(coco_dir: Path):
    inst = json.loads((coco_dir / "annotations" / "instances_val2017.json").read_text())
    cats = {c["id"]: c["name"].lower() for c in inst["categories"]}
    gt = defaultdict(set)
    for a in inst["annotations"]:
        gt[a["image_id"]].add(cats[a["category_id"]])
    return dict(gt)


def categorize_failures(results: list[dict], gt_objects: dict) -> dict:
    """For each false positive / false negative, record context."""
    fp_records = []   # pipeline flagged hallucination but GT says it's there
    fn_records = []   # pipeline confirmed but GT says it's NOT there
    fp_categories = Counter()
    fn_categories = Counter()
    fp_per_image  = Counter()
    fn_per_image  = Counter()

    for r in results:
        coco_id = int(r["image_id"].split("_")[-1])
        if coco_id not in gt_objects:
            continue
        gt_set = gt_objects[coco_id]

        # FP: flagged hallucination, but actually present
        for noun in r.get("hallucinated_nouns", []):
            cat = _canonicalize(noun)
            if cat is None:
                continue
            if cat in gt_set:
                fp_records.append({
                    "image_id":  r["image_id"],
                    "noun":      noun,
                    "category":  cat,
                    "yolo_saw":  list(r.get("detected_objects", [])),
                    "caption":   r.get("original_caption", "")[:120],
                })
                fp_categories[cat] += 1
                fp_per_image[r["image_id"]] += 1

        # FN: confirmed but actually absent
        for noun in r.get("confirmed_nouns", []):
            cat = _canonicalize(noun)
            if cat is None:
                continue
            if cat not in gt_set:
                fn_records.append({
                    "image_id":   r["image_id"],
                    "noun":       noun,
                    "category":   cat,
                    "match_type": r.get("match_details", {}).get(noun, "unknown"),
                    "yolo_saw":   list(r.get("detected_objects", [])),
                    "caption":    r.get("original_caption", "")[:120],
                })
                fn_categories[cat] += 1
                fn_per_image[r["image_id"]] += 1

    # Identify "repeat offender" images (multiple errors on same image)
    repeat_offenders = {img: cnt for img, cnt in fp_per_image.items() if cnt >= 2}
    repeat_offenders.update({img: cnt for img, cnt in fn_per_image.items()
                              if cnt >= 2 and img not in repeat_offenders})

    return {
        "fp_records":        fp_records,
        "fn_records":        fn_records,
        "fp_categories":     dict(fp_categories),
        "fn_categories":     dict(fn_categories),
        "fp_per_image":      dict(fp_per_image),
        "fn_per_image":      dict(fn_per_image),
        "repeat_offenders":  repeat_offenders,
        "total_fp":          len(fp_records),
        "total_fn":          len(fn_records),
        "n_unique_fp_images": len(fp_per_image),
        "n_unique_fn_images": len(fn_per_image),
    }


def fn_breakdown_by_match_type(fn_records):
    """How many false negatives came from each match-type layer?"""
    counter = Counter(r["match_type"] for r in fn_records)
    return dict(counter)


def print_report(stats: dict):
    print(f"\n{'='*72}")
    print(f"  FAILURE ANALYSIS")
    print(f"{'='*72}")
    print(f"  Total false positives (wrongly flagged) : {stats['total_fp']}")
    print(f"    spread across {stats['n_unique_fp_images']} unique images")
    print(f"  Total false negatives (missed halluc.)   : {stats['total_fn']}")
    print(f"    spread across {stats['n_unique_fn_images']} unique images")

    print(f"\n  Top categories causing false positives:")
    print(f"  (pipeline flagged these as hallucinations, but GT says they are there)")
    for cat, n in sorted(stats["fp_categories"].items(),
                         key=lambda x: -x[1])[:10]:
        print(f"    * {cat:<20} : {n} occurrences")

    print(f"\n  Top categories causing false negatives:")
    print(f"  (pipeline confirmed these, but GT says they are NOT there)")
    for cat, n in sorted(stats["fn_categories"].items(),
                         key=lambda x: -x[1])[:10]:
        print(f"    * {cat:<20} : {n} occurrences")

    fn_match = fn_breakdown_by_match_type(stats["fn_records"])
    if fn_match:
        print(f"\n  False negatives by match-type layer (which layer wrongly accepted them):")
        for mt, n in sorted(fn_match.items(), key=lambda x: -x[1]):
            print(f"    * {mt:<12} : {n}")

    if stats["repeat_offenders"]:
        print(f"\n  Repeat-offender images (>=2 errors):")
        for img, cnt in sorted(stats["repeat_offenders"].items(),
                               key=lambda x: -x[1])[:10]:
            print(f"    * {img}: {cnt} errors")

    print(f"\n  Sample false positive examples:")
    for ex in stats["fp_records"][:5]:
        print(f"    * [{ex['image_id']}] '{ex['noun']}' (COCO: {ex['category']})")
        print(f"      YOLO saw: {ex['yolo_saw']}")
        print(f"      Caption: {ex['caption']}")
        print()
    print(f"{'='*72}\n")


def plot_failure(stats: dict, out_path: Path, dpi: int):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.patch.set_facecolor("#F9F9F9")
    fig.suptitle("Failure Analysis: Where Does the Pipeline Go Wrong?",
                 fontsize=13, fontweight="bold")

    # Panel 1: top FP categories
    ax = axes[0]
    ax.set_facecolor("#F9F9F9")
    fp_top = sorted(stats["fp_categories"].items(),
                    key=lambda x: -x[1])[:10]
    if fp_top:
        cats, vals = zip(*fp_top)
        y = np.arange(len(cats))
        bars = ax.barh(y, vals, color="#E74C3C", edgecolor="white")
        for bar, v in zip(bars, vals):
            ax.text(v + 0.1, bar.get_y() + bar.get_height()/2,
                    str(v), va="center", fontsize=9, fontweight="bold")
        ax.set_yticks(y)
        ax.set_yticklabels(cats, fontsize=9)
        ax.invert_yaxis()
    ax.set_xlabel("False Positive Count")
    ax.set_title("Wrongly Flagged Categories\n(YOLO missed -> falsely called hallucination)",
                 fontweight="bold", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)

    # Panel 2: top FN categories
    ax = axes[1]
    ax.set_facecolor("#F9F9F9")
    fn_top = sorted(stats["fn_categories"].items(),
                    key=lambda x: -x[1])[:10]
    if fn_top:
        cats, vals = zip(*fn_top)
        y = np.arange(len(cats))
        bars = ax.barh(y, vals, color="#C0392B", edgecolor="white")
        for bar, v in zip(bars, vals):
            ax.text(v + 0.1, bar.get_y() + bar.get_height()/2,
                    str(v), va="center", fontsize=9, fontweight="bold")
        ax.set_yticks(y)
        ax.set_yticklabels(cats, fontsize=9)
        ax.invert_yaxis()
    ax.set_xlabel("False Negative Count")
    ax.set_title("Wrongly Confirmed Categories\n(YOLO false positive -> pipeline accepted)",
                 fontweight="bold", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)

    # Panel 3: FN breakdown by match-type
    ax = axes[2]
    ax.set_facecolor("#F9F9F9")
    fn_match = fn_breakdown_by_match_type(stats["fn_records"])
    if fn_match:
        types = list(fn_match.keys())
        cnts  = list(fn_match.values())
        colors_map = {"exact": "#27AE60", "multiword": "#3498DB",
                      "synonym": "#F39C12", "wordnet": "#9B59B6",
                      "unknown": "#95A5A6"}
        bar_colors = [colors_map.get(t, "#7F8C8D") for t in types]
        bars = ax.bar(types, cnts, color=bar_colors,
                      edgecolor="white", linewidth=1.5)
        for bar, v in zip(bars, cnts):
            ax.text(bar.get_x() + bar.get_width()/2, v + 0.2,
                    str(v), ha="center", fontsize=10, fontweight="bold")
    ax.set_ylabel("False Negative Count")
    ax.set_title("FN by Match Layer\n(which matcher wrongly accepted YOLO's FP?)",
                 fontweight="bold", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    plt.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close()
    print(f"[+] Failure analysis figure saved: {out_path}")


def main():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--results",  required=True)
    parser.add_argument("--coco-dir", type=Path, default=Path("/coco2017"))
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()

    rpath = Path(args.results)
    odir  = args.output_dir or rpath.parent
    odir.mkdir(parents=True, exist_ok=True)
    stem  = rpath.stem

    print(f"[*] Loading {rpath}...")
    results = json.loads(rpath.read_text())
    print(f"[+] {len(results)} results loaded.")
    print(f"[*] Loading GT from {args.coco_dir}...")
    gt = load_gt(args.coco_dir)

    stats = categorize_failures(results, gt)
    print_report(stats)
    plot_failure(stats, odir / f"{stem}_failure_analysis.png", args.dpi)

    # JSON report (truncate records to keep file small)
    report = {
        "total_fp":          stats["total_fp"],
        "total_fn":          stats["total_fn"],
        "n_unique_fp_images": stats["n_unique_fp_images"],
        "n_unique_fn_images": stats["n_unique_fn_images"],
        "fp_categories":     stats["fp_categories"],
        "fn_categories":     stats["fn_categories"],
        "fn_by_match_type":  fn_breakdown_by_match_type(stats["fn_records"]),
        "repeat_offenders":  stats["repeat_offenders"],
        "fp_examples":       stats["fp_records"][:20],
        "fn_examples":       stats["fn_records"][:20],
    }
    jpath = odir / f"{stem}_failure_analysis.json"
    jpath.write_text(json.dumps(report, indent=2))
    print(f"[+] JSON report saved: {jpath}")


if __name__ == "__main__":
    main()
