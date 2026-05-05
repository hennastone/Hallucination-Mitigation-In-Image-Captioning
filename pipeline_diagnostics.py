"""
pipeline_diagnostics.py
-----------------------
Reports on the pipeline's internal mechanisms:

  - Match type breakdown (exact / multiword / synonym / wordnet)
  - Re-prompting success rate vs strip fallback rate
  - Caption length distributions (original vs corrected)
  - Hallucination distribution per image
  - Detector activity (avg detections per image)

Usage:
    python pipeline_diagnostics.py \
        --results outputs/results_llava_yolo.json
"""

import json
import re
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from collections import Counter


def parse_args():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--results", required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def _tokens(text):
    return re.findall(r"\b[a-z']+\b", text.lower())


def analyze(results: list[dict]) -> dict:
    # 1. Match type usage — across all confirmed nouns
    match_counter = Counter()
    for r in results:
        for noun, mtype in r.get("match_details", {}).items():
            match_counter[mtype] += 1

    # 2. Re-prompting outcome — heuristic check:
    #    If corrected caption STILL contains a hallucinated noun → strip fallback
    #    Otherwise → re-prompt success
    reprompt_success = 0
    strip_fallback   = 0
    no_correction    = 0
    fallback_phrase_used = 0

    for r in results:
        hall = r.get("hallucinated_nouns", [])
        corr = r.get("corrected_caption", "")
        if not hall:
            no_correction += 1
            continue

        corr_lower = corr.lower()
        if "could not be fully verified" in corr_lower:
            fallback_phrase_used += 1

        # Were the hallucinated nouns successfully removed?
        still_present = [n for n in hall
                         if re.search(rf"\b{re.escape(n)}\b", corr_lower)]
        if still_present:
            # Some leaked through — strip likely couldn't fix everything
            strip_fallback += 1
        else:
            # Cleanly removed — could be reprompt success OR strip success
            # We can't perfectly distinguish without re-running, but
            # length collapse suggests strip
            orig_len = len(_tokens(r.get("original_caption", "")))
            corr_len = len(_tokens(corr))
            if orig_len > 0 and corr_len < 0.5 * orig_len:
                strip_fallback += 1   # massive length reduction → likely strip
            else:
                reprompt_success += 1

    # 3. Caption length distribution
    orig_lens = [len(_tokens(r["original_caption"]))  for r in results]
    corr_lens = [len(_tokens(r["corrected_caption"])) for r in results]

    # 4. Hallucinations per image distribution
    halluc_per_image = [len(r.get("hallucinated_nouns", [])) for r in results]

    # 5. Detector activity
    det_per_image = [len(r.get("detected_objects", [])) for r in results]

    return {
        "n":                      len(results),
        "match_counter":          dict(match_counter),
        "no_correction":          no_correction,
        "reprompt_success":       reprompt_success,
        "strip_fallback":         strip_fallback,
        "fallback_phrase_used":   fallback_phrase_used,
        "orig_lens":              orig_lens,
        "corr_lens":              corr_lens,
        "halluc_per_image":       halluc_per_image,
        "det_per_image":          det_per_image,
    }


def print_report(stats: dict):
    n = stats["n"]
    print(f"\n{'='*72}")
    print(f"  PIPELINE DIAGNOSTICS  ({n} images)")
    print(f"{'='*72}")

    # Match types
    total_match = sum(stats["match_counter"].values())
    print(f"  Match-type breakdown ({total_match} confirmed nouns):")
    if total_match > 0:
        for mt, cnt in sorted(stats["match_counter"].items(), key=lambda x: -x[1]):
            pct = cnt / total_match * 100
            print(f"    {mt:<12} : {cnt:>4}  ({pct:>5.1f}%)")
    else:
        print(f"    No match details available.")

    # Correction outcome
    print(f"\n  Correction outcome:")
    print(f"    No correction needed   : {stats['no_correction']:>4} "
          f"({stats['no_correction']/n*100:>5.1f}%)")
    print(f"    Re-prompt success      : {stats['reprompt_success']:>4} "
          f"({stats['reprompt_success']/n*100:>5.1f}%)")
    print(f"    Strip fallback used    : {stats['strip_fallback']:>4} "
          f"({stats['strip_fallback']/n*100:>5.1f}%)")
    print(f"    Fallback phrase emitted: {stats['fallback_phrase_used']:>4} "
          f"({stats['fallback_phrase_used']/n*100:>5.1f}%)")

    # Lengths
    print(f"\n  Caption length (tokens):")
    print(f"    Original  : mean={np.mean(stats['orig_lens']):.1f}  "
          f"median={np.median(stats['orig_lens']):.0f}  "
          f"min={min(stats['orig_lens'])}  max={max(stats['orig_lens'])}")
    print(f"    Corrected : mean={np.mean(stats['corr_lens']):.1f}  "
          f"median={np.median(stats['corr_lens']):.0f}  "
          f"min={min(stats['corr_lens'])}  max={max(stats['corr_lens'])}")
    avg_drop = np.mean(stats['orig_lens']) - np.mean(stats['corr_lens'])
    print(f"    Avg length drop : {avg_drop:.1f} tokens "
          f"({avg_drop/np.mean(stats['orig_lens'])*100:.1f}%)")

    # Hallucinations distribution
    h = stats["halluc_per_image"]
    print(f"\n  Hallucinations per image:")
    print(f"    mean={np.mean(h):.2f}  median={np.median(h):.0f}  "
          f"max={max(h)}  total={sum(h)}")
    print(f"    images with 0 halluc : {sum(1 for v in h if v == 0)}")
    print(f"    images with 1 halluc : {sum(1 for v in h if v == 1)}")
    print(f"    images with ≥3 halluc: {sum(1 for v in h if v >= 3)}")

    # Detector activity
    d = stats["det_per_image"]
    print(f"\n  Detector activity:")
    print(f"    Detections per image : mean={np.mean(d):.1f}  "
          f"median={np.median(d):.0f}  max={max(d)}")
    print(f"{'='*72}\n")


def plot_diagnostics(stats: dict, out_path: Path, dpi: int):
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.patch.set_facecolor("#F9F9F9")
    fig.suptitle("Pipeline Internal Diagnostics", fontsize=13, fontweight="bold")

    # ── Panel 1: Match type breakdown (pie) ──
    ax = axes[0][0]
    ax.set_facecolor("#F9F9F9")
    if stats["match_counter"]:
        types = list(stats["match_counter"].keys())
        cnts  = list(stats["match_counter"].values())
        colors_map = {"exact": "#27AE60", "multiword": "#3498DB",
                      "synonym": "#F39C12", "wordnet": "#9B59B6"}
        c = [colors_map.get(t, "#95A5A6") for t in types]
        ax.pie(cnts, labels=types, colors=c, autopct="%1.1f%%",
               startangle=90,
               wedgeprops=dict(edgecolor="white", linewidth=1.5),
               textprops={"fontsize": 9})
    ax.set_title(f"Match Type Distribution\n({sum(stats['match_counter'].values())} confirmed nouns)",
                 fontweight="bold")

    # ── Panel 2: Correction outcome (bar) ──
    ax = axes[0][1]
    ax.set_facecolor("#F9F9F9")
    labels = ["No\ncorrection", "Re-prompt\nsuccess", "Strip\nfallback"]
    vals   = [stats["no_correction"], stats["reprompt_success"],
              stats["strip_fallback"]]
    colors = ["#95A5A6", "#27AE60", "#E67E22"]
    bars   = ax.bar(labels, vals, color=colors, edgecolor="white", linewidth=1.5)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, v + 0.3,
                str(v), ha="center", fontweight="bold", fontsize=10)
    ax.set_ylabel("# Images")
    ax.set_title("Correction Path", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)

    # ── Panel 3: Hallucinations per image histogram ──
    ax = axes[0][2]
    ax.set_facecolor("#F9F9F9")
    h = stats["halluc_per_image"]
    bins = range(0, max(h) + 2)
    ax.hist(h, bins=bins, color="#E74C3C", edgecolor="white", align="left")
    ax.set_xlabel("Hallucinations per Image")
    ax.set_ylabel("# Images")
    ax.set_title("Hallucination Distribution", fontweight="bold")
    ax.set_xticks(list(bins))
    ax.spines[["top", "right"]].set_visible(False)

    # ── Panel 4: Caption length histograms ──
    ax = axes[1][0]
    ax.set_facecolor("#F9F9F9")
    ol, cl = stats["orig_lens"], stats["corr_lens"]
    bins = np.linspace(0, max(max(ol), max(cl)) + 5, 30)
    ax.hist(ol, bins=bins, alpha=0.6, color="#3498DB",
            label=f"Original (μ={np.mean(ol):.0f})", edgecolor="white")
    ax.hist(cl, bins=bins, alpha=0.6, color="#E67E22",
            label=f"Corrected (μ={np.mean(cl):.0f})", edgecolor="white")
    ax.set_xlabel("Caption Length (tokens)")
    ax.set_ylabel("# Images")
    ax.set_title("Caption Length Distribution", fontweight="bold")
    ax.legend(fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)

    # ── Panel 5: Detections per image histogram ──
    ax = axes[1][1]
    ax.set_facecolor("#F9F9F9")
    d = stats["det_per_image"]
    bins = range(0, max(d) + 2)
    ax.hist(d, bins=bins, color="#27AE60", edgecolor="white", align="left")
    ax.set_xlabel("Detections per Image")
    ax.set_ylabel("# Images")
    ax.set_title("Detector Activity\n(unique class detections per image)",
                 fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)

    # ── Panel 6: Length-vs-hallucination scatter ──
    ax = axes[1][2]
    ax.set_facecolor("#F9F9F9")
    ax.scatter(stats["orig_lens"], stats["halluc_per_image"],
               alpha=0.4, color="#9B59B6", s=20)
    if len(stats["orig_lens"]) > 1:
        # Linear trend line
        z = np.polyfit(stats["orig_lens"], stats["halluc_per_image"], 1)
        xs = np.linspace(min(stats["orig_lens"]), max(stats["orig_lens"]), 100)
        ax.plot(xs, np.polyval(z, xs), "--", color="#2C3E50",
                linewidth=1.5, label=f"slope={z[0]:.3f}")
        ax.legend(fontsize=9)
    ax.set_xlabel("Original Caption Length (tokens)")
    ax.set_ylabel("Hallucinations Found")
    ax.set_title("Caption Length vs Hallucinations", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    plt.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close()
    print(f"[+] Diagnostics figure saved: {out_path}")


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
    plot_diagnostics(stats, odir / f"{stem}_diagnostics.png", args.dpi)

    # JSON report
    report = {
        "n":                    stats["n"],
        "match_counter":        stats["match_counter"],
        "no_correction":        stats["no_correction"],
        "reprompt_success":     stats["reprompt_success"],
        "strip_fallback":       stats["strip_fallback"],
        "fallback_phrase_used": stats["fallback_phrase_used"],
        "caption_length_stats": {
            "orig": {"mean": float(np.mean(stats["orig_lens"])),
                     "median": float(np.median(stats["orig_lens"])),
                     "min":  int(min(stats["orig_lens"])),
                     "max":  int(max(stats["orig_lens"]))},
            "corr": {"mean": float(np.mean(stats["corr_lens"])),
                     "median": float(np.median(stats["corr_lens"])),
                     "min":  int(min(stats["corr_lens"])),
                     "max":  int(max(stats["corr_lens"]))},
        },
        "halluc_per_image_stats": {
            "mean":   float(np.mean(stats["halluc_per_image"])),
            "median": float(np.median(stats["halluc_per_image"])),
            "max":    int(max(stats["halluc_per_image"])),
            "total":  int(sum(stats["halluc_per_image"])),
        },
        "detections_per_image_stats": {
            "mean":   float(np.mean(stats["det_per_image"])),
            "median": float(np.median(stats["det_per_image"])),
            "max":    int(max(stats["det_per_image"])),
        },
    }
    jpath = odir / f"{stem}_diagnostics.json"
    jpath.write_text(json.dumps(report, indent=2))
    print(f"[+] JSON report saved: {jpath}")


if __name__ == "__main__":
    main()
