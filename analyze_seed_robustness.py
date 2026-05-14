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
        --coco-dir /coco2017 \
        --seeds 42 123 7 999 2024 \
        --subsample 100
"""

import json
import re
import math
import random
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from collections import defaultdict


# -- Inline metric implementations (no external deps) -------------------------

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

def _canonicalize(noun: str):
    noun = noun.lower().strip()
    for cat, syns in COCO_SYNONYMS.items():
        if noun == cat or noun in syns:
            return cat
    return None

def _tok(text):
    return re.sub(r"[^a-z0-9\s]", "", text.lower()).split()

def _get_ngrams(tokens, n):
    ng = defaultdict(int)
    for i in range(len(tokens)-n+1):
        ng[tuple(tokens[i:i+n])] += 1
    return ng

def _load_gt(coco_dir: Path):
    inst_path = coco_dir / "annotations" / "instances_val2017.json"
    cap_path  = coco_dir / "annotations" / "captions_val2017.json"
    with open(inst_path) as f:
        inst = json.load(f)
    cats = {c["id"]: c["name"].lower() for c in inst["categories"]}
    gt_obj = defaultdict(set)
    for ann in inst["annotations"]:
        gt_obj[ann["image_id"]].add(cats[ann["category_id"]])
    with open(cap_path) as f:
        cap = json.load(f)
    gt_cap = defaultdict(list)
    for ann in cap["annotations"]:
        gt_cap[ann["image_id"]].append(ann["caption"])
    return dict(gt_obj), dict(gt_cap)


def compute_chair_i(results, gt_obj, field):
    total_m = total_h = 0
    for r in results:
        cid = int(r["image_id"].split("_")[-1])
        if cid not in gt_obj:
            continue
        gt_set = gt_obj[cid]
        words  = re.findall(r"\b[a-z]+\b", r[field].lower())
        mentioned = {_canonicalize(w) for w in words if _canonicalize(w)}
        total_m += len(mentioned)
        total_h += len(mentioned - gt_set)
    return total_h / total_m if total_m else 0


def _doc_freq(all_toks, n_max=4):
    df = {n: defaultdict(int) for n in range(1, n_max+1)}
    for toks in all_toks:
        for n in range(1, n_max+1):
            for ng in set(_get_ngrams(toks, n).keys()):
                df[n][ng] += 1
    return df

def _cider_one(hyp, refs, df, ndocs, n_max=4):
    if not hyp or not refs:
        return 0.0
    total = 0.0
    for n in range(1, n_max+1):
        h_ng  = _get_ngrams(hyp, n)
        r_ngs = [_get_ngrams(r, n) for r in refs]
        df_n  = df.get(n, {})
        idf   = lambda ng: math.log((ndocs+1)/(df_n.get(ng,0)+1))
        clip  = {ng: min(c, max((r.get(ng,0) for r in r_ngs), default=0))
                 for ng,c in h_ng.items()}
        wv    = lambda d: {ng: c*idf(ng) for ng,c in d.items()}
        norm  = lambda v: math.sqrt(sum(x*x for x in v.values())) if v else 0
        hv=wv(clip); hn=norm(hv)
        ns=0.0
        for r in refs:
            rv=wv(_get_ngrams(r,n)); rn=norm(rv)
            if hn and rn:
                ns += sum(hv.get(ng,0)*w for ng,w in rv.items())/(hn*rn)
        total += ns/len(refs) if refs else 0
    return (10.0/n_max)*total

def compute_cider(results, gt_cap, field):
    all_ref = [_tok(ref) for refs in gt_cap.values() for ref in refs]
    df = _doc_freq(all_ref); ndocs=len(all_ref)
    scores = []
    for r in results:
        cid = int(r["image_id"].split("_")[-1])
        if cid not in gt_cap:
            continue
        refs=[_tok(ref) for ref in gt_cap[cid]]
        scores.append(_cider_one(_tok(r[field]), refs, df, ndocs))
    return float(np.mean(scores)) if scores else 0.0

def compute_pipeline_f1(results, gt_obj):
    tp=fp=tn=fn=0
    for r in results:
        cid=int(r["image_id"].split("_")[-1])
        if cid not in gt_obj: continue
        gt_set=gt_obj[cid]
        for noun in r.get("hallucinated_nouns",[]):
            cat=_canonicalize(noun)
            if cat is None: continue
            if cat not in gt_set: tp+=1
            else: fp+=1
        for noun in r.get("confirmed_nouns",[]):
            cat=_canonicalize(noun)
            if cat is None: continue
            if cat in gt_set: tn+=1
            else: fn+=1
    prec = tp/(tp+fp) if (tp+fp) else 0
    rec  = tp/(tp+fn) if (tp+fn) else 0
    f1   = 2*prec*rec/(prec+rec) if (prec+rec) else 0
    return {"precision": prec, "recall": rec, "f1": f1}

def metrics_for_subset(subset, gt_obj, gt_cap):
    return {
        "CHAIR_i_before":  compute_chair_i(subset, gt_obj, "original_caption"),
        "CHAIR_i_after":   compute_chair_i(subset, gt_obj, "corrected_caption"),
        "CIDEr_before":    compute_cider(subset, gt_cap, "original_caption"),
        "CIDEr_after":     compute_cider(subset, gt_cap, "corrected_caption"),
        "F1":              compute_pipeline_f1(subset, gt_obj)["f1"],
        "Precision":       compute_pipeline_f1(subset, gt_obj)["precision"],
        "Recall":          compute_pipeline_f1(subset, gt_obj)["recall"],
    }


# -- Main -----------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--results",    required=True,
                        help="Path to results JSON (should have 150+ images)")
    parser.add_argument("--coco-dir",   type=Path, default=Path("/coco2017"))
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
    gt_obj, gt_cap = _load_gt(args.coco_dir)

    print(f"[*] Running across {len(args.seeds)} seeds "
          f"(subsample={args.subsample} each)...\n")

    metric_keys = ["CHAIR_i_before", "CHAIR_i_after",
                   "CIDEr_before",   "CIDEr_after",
                   "F1", "Precision", "Recall"]

    seed_results = []
    for seed in args.seeds:
        random.seed(seed)
        subset = random.sample(all_results, args.subsample)
        m = metrics_for_subset(subset, gt_obj, gt_cap)
        m["seed"] = seed
        seed_results.append(m)
        print(f"  seed={seed:>5}: CHAIR_i {m['CHAIR_i_before']*100:.1f}%->"
              f"{m['CHAIR_i_after']*100:.1f}%  "
              f"CIDEr {m['CIDEr_before']:.3f}->{m['CIDEr_after']:.3f}  "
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
        scale = 100 if key in ("CHAIR_i_before","CHAIR_i_after",
                               "F1","Precision","Recall") else 1
        unit  = "%" if scale == 100 else ""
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
        ("CIDEr_before",   "CIDEr (Before)",   "",  1,   "#3498DB"),
        ("CIDEr_after",    "CIDEr (After)",    "",   1,   "#2980B9"),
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
