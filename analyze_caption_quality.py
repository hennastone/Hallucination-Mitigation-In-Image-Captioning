"""
analyze_caption_quality.py
--------------------------
Checks corrected captions for linguistic issues:
  - Broken sentence endings (dangling prepositions, articles)
  - Too short (< 5 words) or too long (> 80 words)
  - Missing final punctuation
  - Repeated words (stuttering from bad strip)
  - Detached phrases (comma without subject)
  - Hallucinated nouns still present (re-hallucination)

Usage:
    python analyze_caption_quality.py \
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


# -- Issue detectors ------------------------------------------------------------

# Dangling preposition/article at end: "sitting at ." / "a ." / "the ."
RE_DANGLING_PREP = re.compile(
    r"\b(on|in|at|with|by|near|beside|holding|is|and|of|for|from|a|an|the)\s*[.,]?\s*$",
    re.IGNORECASE,
)

# Repeated adjacent words: "the the", "a a"
RE_REPEATED_WORD = re.compile(r"\b(\w+)\s+\1\b", re.IGNORECASE)

# Starts with lowercase (likely a strip artifact)
RE_LOWERCASE_START = re.compile(r"^[a-z]")

# Broken comma phrase: ends with ", <word>" or "and <word>."
RE_BROKEN_END = re.compile(
    r",\s*\w+\s*\.?\s*$|and\s+\w+\s*\.\s*$", re.IGNORECASE
)

# Fallback phrase inserted by _strip_hallucinated_words
FALLBACK_PHRASE = "the image content could not be fully verified"


def check_caption(text: str) -> list[str]:
    """Return a list of issue labels found in this caption."""
    issues = []
    t = text.strip()

    if not t or len(t) < 5:
        issues.append("too_short")
        return issues

    words = t.split()

    if len(words) < 5:
        issues.append("too_short")
    if len(words) > 80:
        issues.append("too_long")
    if not t[-1] in ".!?":
        issues.append("missing_punctuation")
    if RE_DANGLING_PREP.search(t):
        issues.append("dangling_preposition")
    if RE_REPEATED_WORD.search(t):
        issues.append("repeated_word")
    if RE_LOWERCASE_START.match(t):
        issues.append("lowercase_start")
    if RE_BROKEN_END.search(t):
        issues.append("broken_ending")
    if FALLBACK_PHRASE in t.lower():
        issues.append("fallback_used")

    return issues


def analyze_captions(results: list[dict]) -> dict:
    orig_issues_all  = []
    corr_issues_all  = []
    rehall_counts    = []
    issue_counter_orig  = {}
    issue_counter_corr  = {}
    broken_examples  = []

    for r in results:
        orig = r["original_caption"]
        corr = r["corrected_caption"]
        hall = r["hallucinated_nouns"]

        o_issues = check_caption(orig)
        c_issues = check_caption(corr)

        orig_issues_all.append(o_issues)
        corr_issues_all.append(c_issues)

        for iss in o_issues:
            issue_counter_orig[iss] = issue_counter_orig.get(iss, 0) + 1
        for iss in c_issues:
            issue_counter_corr[iss] = issue_counter_corr.get(iss, 0) + 1

        # Re-hallucination check
        reh = sum(1 for n in hall
                  if re.search(rf"\b{re.escape(n)}\b", corr.lower()))
        rehall_counts.append(reh)

        # Collect broken examples
        if c_issues and r["hallucinated_nouns"]:
            broken_examples.append({
                "image_id":  r["image_id"],
                "corrected": corr,
                "issues":    c_issues,
                "hallucinated": hall,
            })

    n = len(results)
    orig_broken = sum(1 for iss in orig_issues_all if iss)
    corr_broken = sum(1 for iss in corr_issues_all if iss)

    return {
        "n":                n,
        "orig_broken":      orig_broken,
        "corr_broken":      corr_broken,
        "orig_broken_pct":  orig_broken / n * 100,
        "corr_broken_pct":  corr_broken / n * 100,
        "issue_counter_orig": issue_counter_orig,
        "issue_counter_corr": issue_counter_corr,
        "rehall_total":     sum(rehall_counts),
        "rehall_images":    sum(1 for r in rehall_counts if r > 0),
        "broken_examples":  broken_examples[:10],
    }


def print_report(stats: dict):
    n = stats["n"]
    print(f"\n{'='*70}")
    print(f"  LINGUISTIC QUALITY ANALYSIS  ({n} captions)")
    print(f"{'='*70}")
    print(f"                          ORIGINAL    CORRECTED")
    print(f"  Captions with issues  : {stats['orig_broken']:>6} ({stats['orig_broken_pct']:.1f}%)  "
          f"{stats['corr_broken']:>6} ({stats['corr_broken_pct']:.1f}%)")
    print()

    all_keys = sorted(
        set(stats["issue_counter_orig"]) | set(stats["issue_counter_corr"])
    )
    print(f"  {'Issue Type':<25} {'Original':>10} {'Corrected':>11}")
    print("  " + "-"*50)
    for key in all_keys:
        ov = stats["issue_counter_orig"].get(key, 0)
        cv = stats["issue_counter_corr"].get(key, 0)
        flag = " [!]" if cv > ov else (" [OK]" if cv < ov else "")
        print(f"  {key:<25} {ov:>10} {cv:>11}{flag}")

    print()
    print(f"  Re-hallucination:")
    print(f"    Images where flagged nouns reappear : {stats['rehall_images']} / {n}")
    print(f"    Total reappeared nouns              : {stats['rehall_total']}")

    if stats["broken_examples"]:
        print(f"\n  Examples of linguistically broken corrected captions:")
        for ex in stats["broken_examples"][:5]:
            print(f"\n    [{ex['image_id']}]")
            print(f"    Issues    : {', '.join(ex['issues'])}")
            print(f"    Corrected : {ex['corrected'][:120]}")
            print(f"    Removed   : {ex['hallucinated']}")

    print(f"\n{'='*70}\n")


def plot_quality(stats: dict, out_path: Path, dpi: int):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.patch.set_facecolor("#F9F9F9")
    fig.suptitle("Caption Linguistic Quality Analysis",
                 fontsize=13, fontweight="bold")

    # -- Panel 1: Overall broken rate before/after --
    ax = axes[0]
    ax.set_facecolor("#F9F9F9")
    labels = ["Original\nCaption", "Corrected\nCaption"]
    vals   = [stats["orig_broken_pct"], stats["corr_broken_pct"]]
    colors = ["#3498DB", "#E74C3C" if vals[1] > vals[0] else "#27AE60"]
    bars   = ax.bar(labels, vals, color=colors, edgecolor="white",
                    linewidth=1.5, width=0.4)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x()+bar.get_width()/2, v+0.5,
                f"{v:.1f}%", ha="center", fontweight="bold", fontsize=11)
    ax.set_ylabel("% Captions with Issues")
    ax.set_title("Captions with\nAny Linguistic Issue", fontweight="bold")
    ax.set_ylim(0, max(vals)*1.35)
    ax.spines[["top", "right"]].set_visible(False)

    # -- Panel 2: Issue type breakdown --
    ax = axes[1]
    ax.set_facecolor("#F9F9F9")
    all_keys = sorted(
        set(stats["issue_counter_orig"]) | set(stats["issue_counter_corr"])
    )
    x  = np.arange(len(all_keys))
    w  = 0.35
    ov = [stats["issue_counter_orig"].get(k, 0) for k in all_keys]
    cv = [stats["issue_counter_corr"].get(k, 0) for k in all_keys]
    ax.bar(x - w/2, ov, w, label="Original",  color="#3498DB", edgecolor="white")
    ax.bar(x + w/2, cv, w, label="Corrected", color="#E74C3C", edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels(all_keys, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Count")
    ax.set_title("Issue Type Breakdown", fontweight="bold")
    ax.legend(fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)

    # -- Panel 3: Re-hallucination --
    ax = axes[2]
    ax.set_facecolor("#F9F9F9")
    n = stats["n"]
    reh_imgs   = stats["rehall_images"]
    clean_imgs = n - reh_imgs
    colors_pie = ["#27AE60", "#E74C3C"]
    wedges, texts, autotexts = ax.pie(
        [clean_imgs, reh_imgs],
        labels=["No re-hallucination", "Re-hallucinated"],
        colors=colors_pie,
        autopct="%1.1f%%",
        startangle=90,
        wedgeprops=dict(edgecolor="white", linewidth=1.5),
        textprops={"fontsize": 9},
    )
    ax.set_title(f"Re-hallucination\n({stats['rehall_total']} total nouns reappeared)",
                 fontweight="bold")

    plt.tight_layout()
    plt.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close()
    print(f"[+] Quality figure saved: {out_path}")


def main():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--results", required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()

    rpath = Path(args.results)
    odir  = args.output_dir or rpath.parent
    odir.mkdir(parents=True, exist_ok=True)
    stem  = rpath.stem

    print(f"[*] Loading {rpath}...")
    with open(rpath) as f:
        results = json.load(f)
    print(f"[+] {len(results)} results loaded.\n")

    stats = analyze_captions(results)
    print_report(stats)
    plot_quality(stats, odir / f"{stem}_linguistic_quality.png", args.dpi)

    report = {k: v for k, v in stats.items() if k != "broken_examples"}
    jpath  = odir / f"{stem}_linguistic_quality.json"
    with open(jpath, "w") as f:
        json.dump(report, f, indent=2)
    print(f"[+] JSON report saved: {jpath}")


if __name__ == "__main__":
    main()
