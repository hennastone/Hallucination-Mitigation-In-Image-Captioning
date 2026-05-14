"""
latency_distribution.py
-----------------------
Detailed latency analysis of the pipeline:

  - Per-stage latency distributions (median, p95, max)
  - Hallucinated vs clean image latency comparison
  - Total latency histogram with percentile markers
  - Stage breakdown as % of total time

Usage:
    python latency_distribution.py \
        --results outputs/results_llava_yolo.json
"""

import json
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--results", required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def percentiles(values: list[float]) -> dict:
    if not values:
        return {"mean": 0, "median": 0, "p95": 0, "p99": 0, "max": 0, "min": 0}
    arr = np.array(values)
    return {
        "mean":   float(np.mean(arr)),
        "median": float(np.median(arr)),
        "p95":    float(np.percentile(arr, 95)),
        "p99":    float(np.percentile(arr, 99)),
        "max":    float(np.max(arr)),
        "min":    float(np.min(arr)),
    }


def analyze(results: list[dict]) -> dict:
    # Filter results that have latency info
    with_lat = [r for r in results if "latency" in r]
    if not with_lat:
        return {"has_latency": False}

    stages = ["caption_s", "detection_s", "noun_s", "validation_s",
              "correction_s", "total_s"]

    stage_values = {s: [r["latency"].get(s, 0) for r in with_lat] for s in stages}

    # Hallucinated vs clean image latency comparison
    hall_imgs  = [r["latency"]["total_s"]
                  for r in with_lat if r.get("hallucinated_nouns")]
    clean_imgs = [r["latency"]["total_s"]
                  for r in with_lat if not r.get("hallucinated_nouns")]

    return {
        "has_latency":       True,
        "n":                 len(with_lat),
        "stage_percentiles": {s: percentiles(stage_values[s]) for s in stages},
        "stage_values":      stage_values,
        "hall_lat":          hall_imgs,
        "clean_lat":         clean_imgs,
        "hall_lat_stats":    percentiles(hall_imgs),
        "clean_lat_stats":   percentiles(clean_imgs),
    }


def print_report(stats: dict):
    if not stats["has_latency"]:
        print("[!] No latency data found in results JSON.")
        return

    print(f"\n{'='*72}")
    print(f"  LATENCY DISTRIBUTION  ({stats['n']} images)")
    print(f"{'='*72}")
    print(f"  {'Stage':<14} {'Mean':>8} {'Median':>8} {'P95':>8} {'P99':>8} {'Max':>8}")
    print("  " + "-"*60)
    for stage in ["caption_s", "detection_s", "noun_s", "validation_s",
                  "correction_s", "total_s"]:
        p = stats["stage_percentiles"][stage]
        unit = "s"
        # noun and validation use seconds but very small — show 4 decimals
        if stage in ("noun_s", "validation_s"):
            print(f"  {stage:<14} {p['mean']:>7.4f}{unit} {p['median']:>7.4f}{unit} "
                  f"{p['p95']:>7.4f}{unit} {p['p99']:>7.4f}{unit} {p['max']:>7.4f}{unit}")
        else:
            print(f"  {stage:<14} {p['mean']:>7.2f}{unit} {p['median']:>7.2f}{unit} "
                  f"{p['p95']:>7.2f}{unit} {p['p99']:>7.2f}{unit} {p['max']:>7.2f}{unit}")

    # Stage breakdown as % of total
    total_mean = stats["stage_percentiles"]["total_s"]["mean"]
    if total_mean > 0:
        print(f"\n  Stage as % of total mean ({total_mean:.2f}s):")
        for stage in ["caption_s", "detection_s", "noun_s",
                      "validation_s", "correction_s"]:
            mean = stats["stage_percentiles"][stage]["mean"]
            pct  = mean / total_mean * 100
            print(f"    {stage:<14} : {pct:>5.1f}%")

    # Hallucinated vs clean
    n_h = len(stats["hall_lat"])
    n_c = len(stats["clean_lat"])
    print(f"\n  Latency by image type:")
    print(f"    Hallucinated (n={n_h}):")
    p = stats["hall_lat_stats"]
    print(f"      mean={p['mean']:.2f}s  median={p['median']:.2f}s  "
          f"p95={p['p95']:.2f}s  max={p['max']:.2f}s")
    print(f"    Clean (n={n_c}):")
    p = stats["clean_lat_stats"]
    print(f"      mean={p['mean']:.2f}s  median={p['median']:.2f}s  "
          f"p95={p['p95']:.2f}s  max={p['max']:.2f}s")

    # Correction overhead
    if n_h > 0 and n_c > 0:
        overhead = stats["hall_lat_stats"]["mean"] - stats["clean_lat_stats"]["mean"]
        print(f"\n  Average correction overhead: {overhead:.2f}s "
              f"({overhead/stats['clean_lat_stats']['mean']*100:.0f}% over clean baseline)")
    print(f"{'='*72}\n")


def plot_latency(stats: dict, out_path: Path, dpi: int):
    if not stats["has_latency"]:
        print("[!] No latency data — skipping plot.")
        return

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.patch.set_facecolor("#F9F9F9")
    fig.suptitle("Pipeline Latency Distribution", fontsize=13, fontweight="bold")

    # -- Panel 1: Per-stage box plot --
    ax = axes[0][0]
    ax.set_facecolor("#F9F9F9")
    stage_labels = ["Caption", "Detection", "Noun ext.", "Validation", "Correction"]
    stage_keys   = ["caption_s", "detection_s", "noun_s",
                    "validation_s", "correction_s"]
    data = [stats["stage_values"][k] for k in stage_keys]
    bp = ax.boxplot(data, tick_labels=stage_labels, patch_artist=True,
                    medianprops={"color": "white", "linewidth": 2})
    colors = ["#3498DB", "#E74C3C", "#F39C12", "#1ABC9C", "#9B59B6"]
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax.set_ylabel("Time (seconds)")
    ax.set_title("Per-Stage Latency Distribution", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="x", rotation=20)

    # -- Panel 2: Stage breakdown pie --
    ax = axes[0][1]
    ax.set_facecolor("#F9F9F9")
    means = [stats["stage_percentiles"][k]["mean"] for k in stage_keys]
    ax.pie(means, labels=stage_labels, colors=colors,
           autopct="%1.1f%%", startangle=90,
           wedgeprops=dict(edgecolor="white", linewidth=1.5),
           textprops={"fontsize": 9})
    ax.set_title(f"Time Allocation per Stage\n"
                 f"(total mean = {stats['stage_percentiles']['total_s']['mean']:.2f}s)",
                 fontweight="bold")

    # -- Panel 3: Total latency histogram with percentile markers --
    ax = axes[1][0]
    ax.set_facecolor("#F9F9F9")
    totals = stats["stage_values"]["total_s"]
    p = stats["stage_percentiles"]["total_s"]
    ax.hist(totals, bins=30, color="#3498DB", edgecolor="white", alpha=0.8)
    ax.axvline(p["median"], color="#27AE60", linestyle="--",
               linewidth=2, label=f"median={p['median']:.2f}s")
    ax.axvline(p["p95"], color="#E67E22", linestyle="--",
               linewidth=2, label=f"p95={p['p95']:.2f}s")
    ax.axvline(p["max"], color="#E74C3C", linestyle="--",
               linewidth=2, label=f"max={p['max']:.2f}s")
    ax.set_xlabel("Total Pipeline Time (seconds)")
    ax.set_ylabel("# Images")
    ax.set_title("Total Latency Histogram", fontweight="bold")
    ax.legend(fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)

    # -- Panel 4: Hallucinated vs clean --
    ax = axes[1][1]
    ax.set_facecolor("#F9F9F9")
    if stats["hall_lat"] and stats["clean_lat"]:
        ax.hist(stats["clean_lat"], bins=20, alpha=0.6, color="#27AE60",
                label=f"Clean (n={len(stats['clean_lat'])}, "
                      f"μ={stats['clean_lat_stats']['mean']:.2f}s)",
                edgecolor="white")
        ax.hist(stats["hall_lat"],  bins=20, alpha=0.6, color="#E67E22",
                label=f"Hallucinated (n={len(stats['hall_lat'])}, "
                      f"μ={stats['hall_lat_stats']['mean']:.2f}s)",
                edgecolor="white")
        ax.set_xlabel("Total Pipeline Time (seconds)")
        ax.set_ylabel("# Images")
        ax.set_title("Latency: Clean vs Hallucinated Images", fontweight="bold")
        ax.legend(fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    plt.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close()
    print(f"[+] Latency figure saved: {out_path}")


def main():
    args  = parse_args()
    rpath = Path(args.results)
    odir  = args.output_dir or rpath.parent
    odir.mkdir(parents=True, exist_ok=True)
    stem  = rpath.stem

    print(f"[*] Loading {rpath}...")
    results = json.loads(rpath.read_text())
    print(f"[+] {len(results)} results loaded.\n")

    stats = analyze(results)
    print_report(stats)

    if stats.get("has_latency"):
        plot_latency(stats, odir / f"{stem}_latency_distribution.png", args.dpi)

        report = {
            "n":                  stats["n"],
            "stage_percentiles":  stats["stage_percentiles"],
            "hall_lat_stats":     stats["hall_lat_stats"],
            "clean_lat_stats":    stats["clean_lat_stats"],
            "n_hallucinated":     len(stats["hall_lat"]),
            "n_clean":            len(stats["clean_lat"]),
        }
        jpath = odir / f"{stem}_latency_distribution.json"
        jpath.write_text(json.dumps(report, indent=2))
        print(f"[+] JSON report saved: {jpath}")


if __name__ == "__main__":
    main()
