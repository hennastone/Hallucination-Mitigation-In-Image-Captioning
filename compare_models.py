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
import re
import math
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from collections import defaultdict

OUTPUT_DIR = Path("outputs")
COCO_DIR   = Path("coco2017")
INST_ANN   = COCO_DIR / "annotations" / "instances_val2017.json"
CAP_ANN    = COCO_DIR / "annotations" / "captions_val2017.json"


# -- Helpers (self-contained, no evaluate_with_gt import needed) ---------------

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

def _tok(text: str) -> list[str]:
    return re.sub(r"[^a-z0-9\s]", "", text.lower()).split()

def _canonicalize(noun: str) -> str | None:
    noun = noun.lower().strip()
    for cat, syns in COCO_SYNONYMS.items():
        if noun == cat or noun in syns:
            return cat
    return None

def _get_ngrams(tokens, n):
    ng = defaultdict(int)
    for i in range(len(tokens) - n + 1):
        ng[tuple(tokens[i:i+n])] += 1
    return ng

def _load_gt():
    with open(INST_ANN) as f:
        inst = json.load(f)
    cats = {c["id"]: c["name"].lower() for c in inst["categories"]}
    gt_obj = defaultdict(set)
    for ann in inst["annotations"]:
        gt_obj[ann["image_id"]].add(cats[ann["category_id"]])

    with open(CAP_ANN) as f:
        cap = json.load(f)
    gt_cap = defaultdict(list)
    for ann in cap["annotations"]:
        gt_cap[ann["image_id"]].append(ann["caption"])
    return dict(gt_obj), dict(gt_cap)


# -- Metrics --------------------------------------------------------------------

def chair(results, gt_obj, field):
    total_m = total_h = sents = halluc_sents = 0
    for r in results:
        coco_id = int(r["image_id"].split("_")[-1])
        if coco_id not in gt_obj:
            continue
        gt_set = gt_obj[coco_id]
        words  = re.findall(r"\b[a-z]+\b", r[field].lower())
        mentioned = {_canonicalize(w) for w in words if _canonicalize(w)}
        if not mentioned:
            continue
        sents += 1
        halluc = mentioned - gt_set
        total_m += len(mentioned)
        total_h += len(halluc)
        if halluc:
            halluc_sents += 1
    return {
        "CHAIR_i": total_h / total_m     if total_m else 0,
        "CHAIR_s": halluc_sents / sents  if sents   else 0,
        "mentioned": total_m, "hallucinated": total_h,
    }


def _doc_freq(all_toks, n_max=4):
    df = {n: defaultdict(int) for n in range(1, n_max+1)}
    for toks in all_toks:
        for n in range(1, n_max+1):
            for ng in set(_get_ngrams(toks, n).keys()):
                df[n][ng] += 1
    return df

def _cider_score(hyp, refs, df, ndocs, n_max=4):
    if not hyp or not refs:
        return 0.0
    total = 0.0
    for n in range(1, n_max+1):
        h_ng  = _get_ngrams(hyp, n)
        r_ngs = [_get_ngrams(r, n) for r in refs]
        df_n  = df.get(n, {})
        idf   = lambda ng: math.log((ndocs+1)/(df_n.get(ng,0)+1))
        clip  = {ng: min(c, max((r.get(ng,0) for r in r_ngs), default=0))
                 for ng, c in h_ng.items()}
        wv    = lambda d: {ng: c*idf(ng) for ng,c in d.items()}
        norm  = lambda v: math.sqrt(sum(x*x for x in v.values())) if v else 0
        hv = wv(clip); hn = norm(hv)
        ns = 0.0
        for r in refs:
            rv = wv(_get_ngrams(r, n)); rn = norm(rv)
            if hn and rn:
                ns += sum(hv.get(ng,0)*w for ng,w in rv.items())/(hn*rn)
        total += ns/len(refs) if refs else 0
    return (10.0/n_max)*total

def cider_score(results, gt_cap, field):
    all_ref = [_tok(ref) for refs in gt_cap.values() for ref in refs]
    df = _doc_freq(all_ref); ndocs = len(all_ref)
    scores = []
    for r in results:
        cid = int(r["image_id"].split("_")[-1])
        if cid not in gt_cap:
            continue
        refs = [_tok(ref) for ref in gt_cap[cid]]
        scores.append(_cider_score(_tok(r[field]), refs, df, ndocs))
    return float(np.mean(scores)) if scores else 0.0

def _bleu_n(hyp, refs, n):
    from collections import Counter
    h_ng = Counter(tuple(hyp[i:i+n]) for i in range(len(hyp)-n+1))
    if not h_ng:
        return 0, 0
    clipped = 0
    for ng, cnt in h_ng.items():
        max_ref = max(
            sum(1 for i in range(len(r)-n+1) if tuple(r[i:i+n])==ng) for r in refs
        )
        clipped += min(cnt, max_ref)
    return clipped, sum(h_ng.values())

def bleu4_score(results, gt_cap, field):
    scores = []
    for r in results:
        cid = int(r["image_id"].split("_")[-1])
        if cid not in gt_cap:
            continue
        hyp  = _tok(r[field])
        refs = [_tok(ref) for ref in gt_cap[cid]]
        if not hyp:
            scores.append(0.0)
            continue
        precs = []
        for n in range(1, 5):
            num, denom = _bleu_n(hyp, refs, n)
            if denom == 0 or num == 0:
                precs.append(0.0)
            else:
                precs.append(num/denom)
        if any(p == 0 for p in precs):
            scores.append(0.0)
        else:
            bp  = math.exp(1 - min(r for r in [len(r) for r in refs])/len(hyp)) if len(hyp) < min(len(r) for r in refs) else 1.0
            scores.append(bp * math.exp(sum(math.log(p) for p in precs)/4))
    return float(np.mean(scores)) if scores else 0.0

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

def compute_all_metrics(results, gt_obj, gt_cap, label):
    return {
        "label":          label,
        "n_images":       len(results),
        "chair_before":   chair(results, gt_obj, "original_caption"),
        "chair_after":    chair(results, gt_obj, "corrected_caption"),
        "cider_before":   cider_score(results, gt_cap, "original_caption"),
        "cider_after":    cider_score(results, gt_cap, "corrected_caption"),
        "bleu4_before":   bleu4_score(results, gt_cap, "original_caption"),
        "bleu4_after":    bleu4_score(results, gt_cap, "corrected_caption"),
        "latency":        latency_stats(results),
        "pipeline_f1":    _pipeline_f1(results, gt_obj),
    }


def _pipeline_f1(results, gt_obj):
    tp = fp = tn = fn = 0
    for r in results:
        cid = int(r["image_id"].split("_")[-1])
        if cid not in gt_obj:
            continue
        gt_set = gt_obj[cid]
        for noun in r.get("hallucinated_nouns", []):
            cat = _canonicalize(noun)
            if cat is None: continue
            if cat not in gt_set: tp += 1
            else:                 fp += 1
        for noun in r.get("confirmed_nouns", []):
            cat = _canonicalize(noun)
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
    row("CIDEr (before)",   m_a["cider_before"],  m_b["cider_before"])
    row("CIDEr (after)",    m_a["cider_after"],   m_b["cider_after"])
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

    # Panel 2: CIDEr
    grouped_bars(axes[1], ["CIDEr"],
                 ([m_a["cider_before"]], [m_a["cider_after"]]),
                 ([m_b["cider_before"]], [m_b["cider_after"]]),
                 "CIDEr (higher = better)", "Score")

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
    gt_obj, gt_cap = _load_gt()

    print("[*] Computing metrics...")
    m_a = compute_all_metrics(results_a, gt_obj, gt_cap, args.label_a)
    m_b = compute_all_metrics(results_b, gt_obj, gt_cap, args.label_b)

    print_comparison(m_a, m_b)

    fig_path  = OUTPUT_DIR / "model_comparison.png"
    json_path = OUTPUT_DIR / "model_comparison.json"
    plot_comparison(m_a, m_b, fig_path)

    with open(json_path, "w") as f:
        json.dump({"model_a": m_a, "model_b": m_b}, f, indent=2, default=float)
    print(f"[+] Comparison report saved: {json_path}")


if __name__ == "__main__":
    main()
