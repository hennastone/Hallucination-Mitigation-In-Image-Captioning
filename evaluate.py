"""
evaluate.py
-----------
Reads results.json produced by pipeline.py and generates visual and
textual summaries of pipeline performance — without needing COCO GT.

Produces:
  1. Per-image bar chart    — hallucinated / confirmed / non-detectable nouns
  2. Aggregate donut charts — noun distribution before vs after DGCV
  3. Hallucination rate line chart — per-image before/after trend
  4. Re-hallucination analysis   — how often correction fails
  5. Latency breakdown chart     — time per pipeline stage (if available)
  6. Printed summary table       — per-image breakdown

Run:
    python evaluate.py --results outputs/results_llava_yolo.json
    python evaluate.py --results outputs/results_llava_yolo.json --output-dir outputs/eval
"""

import json
import re
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate DGCV pipeline results (no GT required).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--results", default="outputs/results_llava_yolo.json",
                        help="Path to results JSON from pipeline.py")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Directory for output figures. Defaults to same dir as results.")
    parser.add_argument("--dpi", type=int, default=300, help="Figure DPI")
    parser.add_argument("--no-per-image", action="store_true",
                        help="Skip per-image bar chart (slow for large datasets)")
    return parser.parse_args()


def load_results(path: str) -> list[dict]:
    with open(path, "r") as f:
        return json.load(f)


def rehallucination_count(corrected: str, hallucinated: list[str]) -> int:
    text = corrected.lower()
    return sum(1 for n in hallucinated
               if re.search(rf"\b{re.escape(n)}\b", text))


def per_image_stats(results: list[dict]) -> list[dict]:
    rows = []
    for r in results:
        h   = len(r["hallucinated_nouns"])
        c   = len(r["confirmed_nouns"])
        nd  = len(r["non_detectable_nouns"])
        reh = rehallucination_count(r["corrected_caption"], r["hallucinated_nouns"])
        det = h + c
        rows.append({
            "image_id":        r["image_id"],
            "hallucinated":    h,
            "confirmed":       c,
            "non_detectable":  nd,
            "re_hallucinated": reh,
            "before_rate":     h   / det * 100 if det else 0,
            "after_rate":      reh / det * 100 if det else 0,
        })
    return rows


def plot_per_image(rows, out_path, dpi):
    n = len(rows)
    x = np.arange(n)
    w = 0.22
    fig, ax = plt.subplots(figsize=(max(12, n * 0.55), 5))
    fig.patch.set_facecolor("#F9F9F9")
    ax.set_facecolor("#F9F9F9")
    b1 = ax.bar(x - w,  [r["hallucinated"]    for r in rows], w, label="Hallucinated (Before)", color="#E74C3C", edgecolor="white")
    b2 = ax.bar(x,      [r["re_hallucinated"] for r in rows], w, label="Re-hallucinated (After)", color="#E67E22", edgecolor="white")
    b3 = ax.bar(x + w,  [r["confirmed"]       for r in rows], w, label="Confirmed by Detector",  color="#27AE60", edgecolor="white")
    for bars in [b1, b2, b3]:
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                ax.text(bar.get_x() + bar.get_width()/2, h + 0.05,
                        str(int(h)), ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels([r["image_id"][-8:] for r in rows], rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("Number of Nouns")
    ax.set_title("Per-Image: Hallucinated vs Confirmed Nouns — Before and After DGCV",
                 fontweight="bold", fontsize=12)
    ax.legend(fontsize=9)
    ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close()
    print(f"[+] Per-image chart saved: {out_path}")


def plot_aggregate(results, rows, out_path, dpi):
    total_h   = sum(r["hallucinated"]    for r in rows)
    total_c   = sum(r["confirmed"]       for r in rows)
    total_nd  = sum(r["non_detectable"]  for r in rows)
    total_reh = sum(r["re_hallucinated"] for r in rows)
    total_fixed = total_h - total_reh

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.patch.set_facecolor("#F9F9F9")
    fig.suptitle("Noun Distribution: Before vs After DGCV", fontsize=13, fontweight="bold")

    COLORS = {"Hallucinated": "#E74C3C", "Confirmed": "#27AE60",
              "Not Verifiable": "#95A5A6", "Re-hallucinated": "#E67E22", "Fixed": "#3498DB"}

    def donut(ax, sizes, labels, colors, center_text, title):
        ax.pie([max(s,0) for s in sizes], labels=labels, colors=colors,
               autopct=lambda p: f"{p:.1f}%" if p > 0 else "",
               startangle=90,
               wedgeprops=dict(width=0.55, edgecolor="white", linewidth=1.5),
               textprops={"fontsize": 9})
        ax.text(0, 0, center_text, ha="center", va="center",
                fontsize=10, fontweight="bold")
        ax.set_title(title, fontsize=11, fontweight="bold")

    donut(axes[0],
          [total_h, total_c, total_nd],
          ["Hallucinated", "Confirmed", "Not Verifiable"],
          [COLORS["Hallucinated"], COLORS["Confirmed"], COLORS["Not Verifiable"]],
          f"{total_h}\nhalluc.",
          f"Before DGCV (total: {total_h+total_c+total_nd})")

    donut(axes[1],
          [total_reh, total_fixed + total_c, total_nd],
          ["Re-hallucinated", "Fixed / Confirmed", "Not Verifiable"],
          [COLORS["Re-hallucinated"], COLORS["Fixed"], COLORS["Not Verifiable"]],
          f"{total_reh}\nremain",
          f"After DGCV (total: {total_reh+total_fixed+total_c+total_nd})")

    plt.tight_layout()
    plt.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close()
    print(f"[+] Aggregate chart saved: {out_path}")


def plot_hallucination_rate(rows, out_path, dpi):
    before = [r["before_rate"] for r in rows]
    after  = [r["after_rate"]  for r in rows]
    x      = np.arange(len(rows))

    fig, ax = plt.subplots(figsize=(max(8, len(rows)*0.5), 4))
    fig.patch.set_facecolor("#F9F9F9")
    ax.set_facecolor("#F9F9F9")
    ax.plot(x, before, "o-",  color="#E74C3C", linewidth=2, markersize=5, label="Before DGCV")
    ax.plot(x, after,  "s--", color="#27AE60", linewidth=2, markersize=5, label="After DGCV")
    ax.fill_between(x, before, after, alpha=0.10, color="#3498DB")
    avg_b, avg_a = np.mean(before), np.mean(after)
    ax.axhline(avg_b, color="#E74C3C", linestyle=":", linewidth=1.2, alpha=0.6)
    ax.axhline(avg_a, color="#27AE60", linestyle=":", linewidth=1.2, alpha=0.6)
    ax.text(len(rows)-0.5, avg_b+1.5, f"avg {avg_b:.1f}%", color="#E74C3C", fontsize=8)
    ax.text(len(rows)-0.5, avg_a+1.5, f"avg {avg_a:.1f}%", color="#27AE60", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"img{i+1}" for i in range(len(rows))],
                       fontsize=7, rotation=45, ha="right")
    ax.set_ylabel("Hallucination Rate (%)")
    ax.set_ylim(-5, max(max(before)+10, 20))
    ax.set_title("Hallucination Rate Per Image — Before vs After DGCV",
                 fontweight="bold", fontsize=12)
    ax.legend(fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close()
    print(f"[+] Hallucination rate chart saved: {out_path}")


def plot_rehallucination(results, rows, out_path, dpi):
    full_success = sum(1 for r in rows if r["hallucinated"] > 0 and r["re_hallucinated"] == 0)
    partial_fail = sum(1 for r in rows if r["hallucinated"] > 0 and r["re_hallucinated"] > 0)
    no_correction= sum(1 for r in rows if r["hallucinated"] == 0)
    total_h_words= sum(r["hallucinated"]    for r in rows)
    total_reh    = sum(r["re_hallucinated"] for r in rows)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.patch.set_facecolor("#F9F9F9")
    fig.suptitle("Caption Correction Analysis", fontsize=13, fontweight="bold")

    ax = axes[0]
    ax.set_facecolor("#F9F9F9")
    labels = ["No hallucinations\n(unchanged)", "Fully corrected", "Partially\ncorrected"]
    vals   = [no_correction, full_success, partial_fail]
    colors = ["#95A5A6", "#27AE60", "#E67E22"]
    bars = ax.bar(labels, vals, color=colors, edgecolor="white", linewidth=1.5)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x()+bar.get_width()/2, v+0.3,
                str(v), ha="center", fontweight="bold", fontsize=10)
    ax.set_ylabel("Number of Images")
    ax.set_title("Correction Outcome per Image", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1]
    ax.set_facecolor("#F9F9F9")
    removed = total_h_words - total_reh
    w_labels = ["Successfully\nRemoved", "Still Present\n(Re-hallucinated)"]
    w_vals   = [removed, total_reh]
    w_colors = ["#27AE60", "#E74C3C"]
    bars = ax.bar(w_labels, w_vals, color=w_colors, edgecolor="white", linewidth=1.5)
    for bar, v in zip(bars, w_vals):
        pct = v / total_h_words * 100 if total_h_words else 0
        ax.text(bar.get_x()+bar.get_width()/2, v+0.2,
                f"{v} ({pct:.0f}%)", ha="center", fontweight="bold", fontsize=10)
    ax.set_ylabel("Number of Hallucinated Nouns")
    ax.set_title("Word-Level Correction Rate", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    plt.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close()
    print(f"[+] Correction analysis chart saved: {out_path}")


def plot_latency(results, out_path, dpi):
    lats = [r["latency"] for r in results if "latency" in r]
    if not lats:
        print("    [!] No latency data — skipping latency chart.")
        return

    stages = ["caption_s", "detection_s", "noun_s", "correction_s"]
    labels = ["Caption\nGeneration", "Object\nDetection",
              "Noun\nExtraction", "Caption\nCorrection"]
    colors = ["#3498DB", "#E74C3C", "#F39C12", "#9B59B6"]
    avgs   = [sum(l.get(s, 0) for l in lats)/len(lats) for s in stages]
    total_avg = sum(avgs)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.patch.set_facecolor("#F9F9F9")
    fig.suptitle("Pipeline Latency Analysis", fontsize=13, fontweight="bold")

    ax = axes[0]
    ax.set_facecolor("#F9F9F9")
    y    = np.arange(len(labels))
    bars = ax.barh(y, avgs, color=colors, edgecolor="white", linewidth=1.2)
    for bar, v in zip(bars, avgs):
        ax.text(v+0.02, bar.get_y()+bar.get_height()/2,
                f"{v:.2f}s", va="center", fontsize=9, fontweight="bold")
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Average Time (seconds)")
    ax.set_title(f"Avg per Stage (total: {total_avg:.2f}s)", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1]
    ax.set_facecolor("#F9F9F9")
    totals = [l.get("total_s", 0) for l in lats]
    ax.plot(range(len(totals)), totals, "o-", color="#2C3E50",
            linewidth=1.5, markersize=4, alpha=0.7)
    ax.axhline(np.mean(totals), color="#E74C3C", linestyle="--",
               linewidth=1.5, label=f"avg {np.mean(totals):.2f}s")
    ax.set_xlabel("Image Index"); ax.set_ylabel("Total Time (seconds)")
    ax.set_title("Per-Image Total Latency", fontweight="bold")
    ax.legend(fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    plt.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close()
    print(f"[+] Latency chart saved: {out_path}")


def print_summary(results, rows):
    total_h   = sum(r["hallucinated"]    for r in rows)
    total_c   = sum(r["confirmed"]       for r in rows)
    total_nd  = sum(r["non_detectable"]  for r in rows)
    total_reh = sum(r["re_hallucinated"] for r in rows)
    total_det = total_h + total_c
    avg_b = np.mean([r["before_rate"] for r in rows])
    avg_a = np.mean([r["after_rate"]  for r in rows])
    hall_images  = sum(1 for r in rows if r["hallucinated"] > 0)
    clean_images = len(rows) - hall_images

    lats = [r["latency"] for r in results if "latency" in r]

    print(f"\n{'='*70}")
    print(f"  EVALUATION SUMMARY  ({len(results)} images)")
    print(f"{'='*70}")
    print(f"  Images with hallucinations : {hall_images}")
    print(f"  Clean images               : {clean_images}")
    print(f"")
    print(f"  Total nouns extracted      : {total_h+total_c+total_nd}")
    print(f"    Detectable (YOLO scope)  : {total_det}")
    print(f"    Non-detectable           : {total_nd}")
    print(f"  Total hallucinations       : {total_h}")
    print(f"  Still present after fix    : {total_reh}")
    print(f"  Successfully removed       : {total_h - total_reh}")
    print(f"")
    print(f"  Hallucination rate BEFORE  : {avg_b:.1f}%  (detectable nouns only)")
    print(f"  Hallucination rate AFTER   : {avg_a:.1f}%")
    print(f"  Absolute reduction         : {avg_b - avg_a:.1f} pp")
    if lats:
        avg_total = sum(l.get("total_s",0) for l in lats)/len(lats)
        print(f"")
        print(f"  Avg pipeline latency       : {avg_total:.2f}s / image")
    print(f"{'='*70}\n")

    display = rows[:20]
    print(f"  Per-image breakdown (first {len(display)} of {len(rows)}):")
    print(f"  {'Image ID':<26} {'Halluc':>7} {'ReHall':>7} {'Confirm':>8} {'Before%':>8} {'After%':>7}")
    print("  " + "-"*68)
    for r in display:
        print(f"  {r['image_id']:<26} {r['hallucinated']:>7} "
              f"{r['re_hallucinated']:>7} {r['confirmed']:>8} "
              f"{r['before_rate']:>7.1f}% {r['after_rate']:>6.1f}%")
    if len(rows) > 20:
        print(f"  ... ({len(rows)-20} more in JSON)")
    print()


def main():
    args = parse_args()
    results_path = Path(args.results)
    if not results_path.exists():
        print(f"[!] Not found: {results_path}")
        return

    out_dir = args.output_dir or results_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = results_path.stem

    print(f"[*] Loading {results_path}...")
    results = load_results(str(results_path))
    print(f"[+] Loaded {len(results)} results.\n")

    rows = per_image_stats(results)
    print_summary(results, rows)

    if not args.no_per_image:
        plot_per_image(rows, out_dir / f"{stem}_per_image.png", args.dpi)

    plot_aggregate(results, rows, out_dir / f"{stem}_aggregate.png", args.dpi)
    plot_hallucination_rate(rows,  out_dir / f"{stem}_hall_rate.png",  args.dpi)
    plot_rehallucination(results, rows, out_dir / f"{stem}_correction.png", args.dpi)
    plot_latency(results, out_dir / f"{stem}_latency.png", args.dpi)

    print(f"\n[+] All outputs saved to: {out_dir}/")
    print(f"    Files: {stem}_*.png")


if __name__ == "__main__":
    main()
