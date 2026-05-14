"""
analyze_sample_distribution.py
-------------------------------
Analyzes the COCO category distribution of sampled images and compares
it against the full val2017 distribution. Reports any bias.

Usage:
    python analyze_sample_distribution.py \
        --results outputs/results_llava_yolo.json \
        --coco-dir /coco2017
"""

import json
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from collections import defaultdict, Counter


def parse_args():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--results", required=True,
                        help="Path to results JSON from pipeline.py")
    parser.add_argument("--coco-dir", type=Path, default=Path("/coco2017"),
                        help="Root COCO dataset directory")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Where to save figures (default: same dir as results)")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--top-n", type=int, default=20,
                        help="Show top-N categories in chart")
    return parser.parse_args()


def load_coco_annotations(coco_dir: Path):
    inst_path = coco_dir / "annotations" / "instances_val2017.json"
    with open(inst_path) as f:
        data = json.load(f)

    categories = {c["id"]: c["name"] for c in data["categories"]}

    # Full val2017 distribution: image_id -> set of category names
    full_dist = defaultdict(set)
    for ann in data["annotations"]:
        full_dist[ann["image_id"]].add(categories[ann["category_id"]])

    # Category -> count of images containing it (full val2017)
    full_cat_counts = Counter()
    for cats in full_dist.values():
        for c in cats:
            full_cat_counts[c] += 1

    total_full_images = len(full_dist)
    return full_dist, full_cat_counts, total_full_images, categories


def analyze(results: list[dict], full_dist: dict,
             full_cat_counts: Counter, total_full: int) -> dict:
    """Compare sampled distribution vs full val2017 distribution."""
    sampled_ids = []
    for r in results:
        coco_id = int(r["image_id"].split("_")[-1])
        sampled_ids.append(coco_id)

    total_sample = len(sampled_ids)

    # Sampled category counts
    sample_cat_counts = Counter()
    for cid in sampled_ids:
        for cat in full_dist.get(cid, set()):
            sample_cat_counts[cat] += 1

    # Compute frequency (proportion of images containing each category)
    all_cats = sorted(set(full_cat_counts.keys()) | set(sample_cat_counts.keys()))
    rows = []
    for cat in all_cats:
        full_freq   = full_cat_counts[cat]   / total_full   * 100
        sample_freq = sample_cat_counts[cat] / total_sample * 100
        bias        = sample_freq - full_freq   # positive = overrepresented
        rows.append({
            "category":    cat,
            "full_freq":   full_freq,
            "sample_freq": sample_freq,
            "bias":        bias,
            "full_count":  full_cat_counts[cat],
            "sample_count":sample_cat_counts[cat],
        })

    rows.sort(key=lambda x: abs(x["bias"]), reverse=True)

    # Summary statistics
    biases = [r["bias"] for r in rows]
    max_bias_cat = rows[0]
    mean_abs_bias = np.mean([abs(b) for b in biases])

    return {
        "total_sample":    total_sample,
        "total_full":      total_full,
        "rows":            rows,
        "mean_abs_bias":   mean_abs_bias,
        "max_bias_cat":    max_bias_cat,
        "sample_cat_counts": dict(sample_cat_counts),
    }


def print_report(stats: dict):
    print(f"\n{'='*72}")
    print(f"  SAMPLE CATEGORY DISTRIBUTION ANALYSIS")
    print(f"  Sample: {stats['total_sample']} images  |  "
          f"Full val2017: {stats['total_full']} images")
    print(f"{'='*72}")
    print(f"  Mean absolute bias across all categories : {stats['mean_abs_bias']:.2f} pp")
    mb = stats["max_bias_cat"]
    print(f"  Most biased category : '{mb['category']}' "
          f"({mb['sample_freq']:.1f}% sampled vs {mb['full_freq']:.1f}% full, "
          f"bias={mb['bias']:+.1f} pp)")
    print()

    print(f"  {'Category':<22} {'Full %':>8} {'Sample %':>10} {'Bias':>8}  {'Assessment'}")
    print("  " + "-"*68)
    for r in sorted(stats["rows"], key=lambda x: x["full_freq"], reverse=True)[:25]:
        bias    = r["bias"]
        assess  = ("overrep." if bias > 3 else
                   "underrep." if bias < -3 else "ok")
        marker  = " [!]" if abs(bias) > 5 else ""
        print(f"  {r['category']:<22} {r['full_freq']:>7.1f}% "
              f"{r['sample_freq']:>9.1f}% {bias:>+7.1f} pp  {assess}{marker}")
    print()

    # Overall bias assessment
    large_bias = [r for r in stats["rows"] if abs(r["bias"]) > 5]
    if large_bias:
        print(f"  [!] {len(large_bias)} categories have >5pp bias:")
        for r in large_bias:
            print(f"      * {r['category']}: {r['bias']:+.1f} pp")
    else:
        print(f"  [[OK]] No category has >5 pp bias — sample is well-distributed.")
    print(f"{'='*72}\n")


def plot_distribution(stats: dict, top_n: int, out_path: Path, dpi: int):
    rows = stats["rows"]

    # Sort by full_freq for the main chart (top N by frequency)
    top_rows = sorted(rows, key=lambda x: x["full_freq"], reverse=True)[:top_n]
    cats     = [r["category"] for r in top_rows]
    full_f   = [r["full_freq"]   for r in top_rows]
    sample_f = [r["sample_freq"] for r in top_rows]

    fig, axes = plt.subplots(1, 2, figsize=(18, 6))
    fig.patch.set_facecolor("#F9F9F9")
    fig.suptitle(f"COCO Category Distribution: Sample vs Full val2017\n"
                 f"(n={stats['total_sample']} sampled, "
                 f"n={stats['total_full']} full)",
                 fontsize=13, fontweight="bold")

    # -- Panel 1: Grouped bar — top N categories --
    ax = axes[0]
    ax.set_facecolor("#F9F9F9")
    y = np.arange(len(cats))
    w = 0.38
    ax.barh(y + w/2, full_f,   w, color="#3498DB", label="Full val2017", edgecolor="white")
    ax.barh(y - w/2, sample_f, w, color="#E74C3C", label="Sample",       edgecolor="white")
    ax.set_yticks(y)
    ax.set_yticklabels(cats, fontsize=8)
    ax.set_xlabel("% of images containing category")
    ax.set_title(f"Top {top_n} Categories by Frequency", fontweight="bold")
    ax.legend(fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)

    # -- Panel 2: Bias chart (sorted by abs bias) --
    ax = axes[1]
    ax.set_facecolor("#F9F9F9")
    bias_rows = sorted(rows, key=lambda x: x["bias"], reverse=True)[:top_n*2]
    b_cats  = [r["category"] for r in bias_rows]
    b_vals  = [r["bias"]     for r in bias_rows]
    b_colors= ["#E74C3C" if v > 0 else "#3498DB" for v in b_vals]
    y2 = np.arange(len(b_cats))
    ax.barh(y2, b_vals, color=b_colors, edgecolor="white", linewidth=0.8)
    ax.axvline(0, color="#2C3E50", linewidth=1)
    ax.axvline( 5, color="#E74C3C", linewidth=1, linestyle="--", alpha=0.5)
    ax.axvline(-5, color="#3498DB", linewidth=1, linestyle="--", alpha=0.5)
    ax.set_yticks(y2)
    ax.set_yticklabels(b_cats, fontsize=8)
    ax.set_xlabel("Bias (sample % − full %)")
    ax.set_title("Category Bias\n(red=overrep., blue=underrep., dashed=±5pp threshold)",
                 fontweight="bold", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    plt.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close()
    print(f"[+] Distribution figure saved: {out_path}")


def main():
    args  = parse_args()
    rpath = Path(args.results)
    odir  = args.output_dir or rpath.parent
    odir.mkdir(parents=True, exist_ok=True)
    stem  = rpath.stem

    print(f"[*] Loading results from {rpath}...")
    with open(rpath) as f:
        results = json.load(f)
    print(f"[+] {len(results)} results loaded.")

    print(f"[*] Loading COCO annotations from {args.coco_dir}...")
    full_dist, full_cat_counts, total_full, categories = \
        load_coco_annotations(args.coco_dir)

    stats = analyze(results, full_dist, full_cat_counts, total_full)
    print_report(stats)
    plot_distribution(stats, args.top_n,
                      odir / f"{stem}_category_distribution.png", args.dpi)

    # Save JSON report
    report = {
        "total_sample":   stats["total_sample"],
        "total_full":     stats["total_full"],
        "mean_abs_bias":  stats["mean_abs_bias"],
        "max_bias_cat":   stats["max_bias_cat"],
        "categories":     stats["rows"],
    }
    jpath = odir / f"{stem}_category_distribution.json"
    with open(jpath, "w") as f:
        json.dump(report, f, indent=2)
    print(f"[+] JSON report saved: {jpath}")


if __name__ == "__main__":
    main()
