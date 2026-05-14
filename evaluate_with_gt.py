"""
evaluate_with_gt.py
-------------------
Validates the DGCV pipeline against MS-COCO ground truth annotations.

Answers three critical questions:
  1. Did YOLO miss anything? (detector recall vs GT)
  2. Did LLaVA actually hallucinate, or was the pipeline wrong? (true hallucinations)
  3. Does the corrected caption match human-written captions? (CIDEr-like quality)

Inputs:
  - outputs/results.json       (from pipeline.py)
  - /coco2017/annotations/instances_val2017.json   (object GT)
  - /coco2017/annotations/captions_val2017.json    (caption GT)

Run:
    python evaluate_with_gt.py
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


# -- COCO 80-class name list (supercategory -> class names) ---------------------
# COCO category name normalization — maps to the same form as YOLO_DETECTABLE
COCO_CATEGORY_SYNONYMS = {
    "person":       {"person", "man", "woman", "boy", "girl", "child", "people",
                     "player", "rider", "athlete", "pedestrian", "kid", "adult"},
    "bicycle":      {"bicycle", "bike", "cycle"},
    "car":          {"car", "vehicle", "automobile", "sedan"},
    "motorcycle":   {"motorcycle", "motorbike", "scooter"},
    "airplane":     {"airplane", "plane", "aircraft", "jet"},
    "bus":          {"bus"},
    "train":        {"train", "locomotive"},
    "truck":        {"truck", "lorry", "pickup"},
    "boat":         {"boat", "ship", "vessel"},
    "couch":        {"couch", "sofa", "settee"},
    "tv":           {"tv", "television", "monitor", "screen"},
    "cell phone":   {"cell phone", "phone", "smartphone", "mobile"},
    "dining table": {"dining table", "table", "desk"},
    "potted plant": {"potted plant", "plant", "flower", "pot"},
    "hot dog":      {"hot dog", "hotdog", "sausage"},
    "sports ball":  {"sports ball", "ball", "football", "basketball", "soccer ball"},
    "tennis racket":{"tennis racket", "racket"},
    "baseball bat": {"baseball bat", "bat"},
    "baseball glove":{"baseball glove", "glove", "mitt"},
    "wine glass":   {"wine glass", "glass", "goblet"},
    "teddy bear":   {"teddy bear", "teddy", "bear"},
    # (The rest of the 80 classes match their own name directly.)
}


def canonicalize_to_coco(noun: str) -> str | None:
    """
    Map a free-text noun to its canonical COCO category name (or None if
    it doesn't correspond to any COCO class).
    """
    noun = noun.lower().strip()
    for coco_cat, synonyms in COCO_CATEGORY_SYNONYMS.items():
        if noun == coco_cat or noun in synonyms:
            return coco_cat
    # If the noun is already an exact COCO class name not in synonyms dict
    return None  # Caller will also check against raw COCO class names


# -- Load COCO ground truth -----------------------------------------------------

def load_coco_gt():
    print(f"[*] Loading COCO instance annotations...")
    with open(INST_ANN, "r") as f:
        inst_data = json.load(f)

    # image_id -> set of COCO category names present in that image
    categories = {c["id"]: c["name"].lower() for c in inst_data["categories"]}
    image_to_classes = defaultdict(set)
    for ann in inst_data["annotations"]:
        image_to_classes[ann["image_id"]].add(categories[ann["category_id"]])

    print(f"[*] Loading COCO caption annotations...")
    with open(CAP_ANN, "r") as f:
        cap_data = json.load(f)

    # image_id -> list of human caption strings
    image_to_captions = defaultdict(list)
    for ann in cap_data["annotations"]:
        image_to_captions[ann["image_id"]].append(ann["caption"])

    print(f"[+] Loaded GT for {len(image_to_classes)} images, "
          f"{len(image_to_captions)} captioned images.\n")
    return dict(image_to_classes), dict(image_to_captions), set(categories.values())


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
        coco_id = int(r["image_id"].split("_")[-1])
        if coco_id not in gt_objects:
            continue

        gt_set   = gt_objects[coco_id]
        yolo_set = set()
        for label in r["detected_objects"]:
            label = label.lower()
            if label in gt_set or any(label in s for s in COCO_CATEGORY_SYNONYMS.values()):
                # Normalize YOLO output to COCO class name
                for cat, syns in COCO_CATEGORY_SYNONYMS.items():
                    if label == cat or label in syns:
                        yolo_set.add(cat)
                        break
                else:
                    yolo_set.add(label)
            else:
                yolo_set.add(label)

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
        coco_id = int(r["image_id"].split("_")[-1])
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


# -- Validation 3: Simplified CHAIR metric --------------------------------------

def compute_chair(results: list[dict], gt_objects: dict) -> dict:
    """
    CHAIR_i : fraction of mentioned objects that are hallucinated (per-instance)
    CHAIR_s : fraction of sentences/captions with at least one hallucination

    Computed on the ORIGINAL caption (baseline) and the CORRECTED caption
    (after DGCV) so we can show the improvement.
    """
    def _score(caption_field: str):
        total_mentioned = 0
        total_halluc    = 0
        sentences       = 0
        halluc_sentences = 0

        for r in results:
            coco_id = int(r["image_id"].split("_")[-1])
            if coco_id not in gt_objects:
                continue
            gt_set = gt_objects[coco_id]

            # Extract COCO-mappable nouns from the target caption
            caption_words = re.findall(r"\b[a-z]+\b", r[caption_field].lower())
            mentioned_classes = set()
            for w in caption_words:
                cat = canonicalize_to_coco(w)
                if cat:
                    mentioned_classes.add(cat)

            if not mentioned_classes:
                continue

            sentences += 1
            halluc_in_this = mentioned_classes - gt_set
            total_mentioned += len(mentioned_classes)
            total_halluc    += len(halluc_in_this)
            if halluc_in_this:
                halluc_sentences += 1

        chair_i = total_halluc / total_mentioned if total_mentioned > 0 else 0
        chair_s = halluc_sentences / sentences   if sentences > 0 else 0
        return {
            "CHAIR_i": chair_i,
            "CHAIR_s": chair_s,
            "mentioned": total_mentioned,
            "hallucinated": total_halluc,
            "sentences": sentences,
            "halluc_sentences": halluc_sentences,
        }

    return {
        "before": _score("original_caption"),
        "after":  _score("corrected_caption"),
    }


# -- Validation 4: CIDEr metric ------------------------------------------------
# CIDEr measures how similar a generated caption is to a set of human
# reference captions. Higher is better (0.0 = no overlap, ~1.0 = human-level).
# We implement CIDEr-D (the standard variant) from scratch.

def _tokenize(text: str) -> list[str]:
    """Lowercase, remove punctuation, split into tokens."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    return text.split()


def _get_ngrams(tokens: list[str], n: int) -> dict:
    """Return a frequency dict of n-grams from a token list."""
    ngrams = defaultdict(int)
    for i in range(len(tokens) - n + 1):
        ngrams[tuple(tokens[i:i+n])] += 1
    return ngrams


def _compute_doc_freq(all_refs_tokens: list[list[str]], n_max: int = 4) -> dict[int, dict]:
    """
    For each n (1..n_max), count how many reference documents contain each n-gram.
    Returns {n: {ngram: doc_count}}.
    """
    doc_freq = {n: defaultdict(int) for n in range(1, n_max + 1)}
    for ref_tokens in all_refs_tokens:
        for n in range(1, n_max + 1):
            seen = set(_get_ngrams(ref_tokens, n).keys())
            for ngram in seen:
                doc_freq[n][ngram] += 1
    return doc_freq


def _cider_d_score(
    hyp_tokens: list[str],
    refs_tokens: list[list[str]],
    doc_freq: dict,
    num_docs: int,
    n_max: int = 4,
    sigma: float = 6.0,
    use_length_penalty: bool = True,
) -> float:
    """
    Compute CIDEr-D score for a single hypothesis against its references.

    Note: standard CIDEr-D uses sigma=6.0, designed for the case where
    hypothesis and reference captions are similarly short (~10 tokens).
    When the hypothesis is much longer (e.g. detailed VLM captions of
    50+ tokens), the Gaussian penalty collapses to ~0 and skews scores.
    Use sigma=15-20 or set `use_length_penalty=False` in that case.
    """
    if not hyp_tokens or not refs_tokens:
        return 0.0

    scores_per_n = []

    for n in range(1, n_max + 1):
        hyp_ngrams  = _get_ngrams(hyp_tokens, n)
        refs_ngrams = [_get_ngrams(r, n) for r in refs_tokens]
        df_n        = doc_freq.get(n, {})

        def idf(ngram):
            df = df_n.get(ngram, 0)
            return math.log((num_docs + 1.0) / (df + 1.0))

        # Clip hypothesis n-grams by max reference count
        clipped = {}
        for ngram, count in hyp_ngrams.items():
            max_ref = max((r.get(ngram, 0) for r in refs_ngrams), default=0)
            clipped[ngram] = min(count, max_ref)

        def weighted_vec(ngrams_dict):
            return {ng: cnt * idf(ng) for ng, cnt in ngrams_dict.items()}

        def vec_norm(v):
            s = sum(x * x for x in v.values())
            return math.sqrt(s) if s > 0 else 0.0

        hyp_vec  = weighted_vec(clipped)
        hyp_norm = vec_norm(hyp_vec)

        n_score = 0.0
        for i, ref_tokens_i in enumerate(refs_tokens):
            ref_vec  = weighted_vec(_get_ngrams(ref_tokens_i, n))
            ref_norm = vec_norm(ref_vec)

            if hyp_norm == 0 or ref_norm == 0:
                continue

            dot = sum(hyp_vec.get(ng, 0.0) * w for ng, w in ref_vec.items())
            cos = dot / (hyp_norm * ref_norm)

            if use_length_penalty:
                ref_len = len(refs_tokens[i])
                hyp_len = len(hyp_tokens)
                penalty = math.exp(-((hyp_len - ref_len) ** 2) / (2.0 * sigma ** 2))
                n_score += penalty * cos
            else:
                n_score += cos

        if refs_tokens:
            n_score /= len(refs_tokens)

        scores_per_n.append(n_score)

    return (10.0 / n_max) * sum(scores_per_n)


def compute_cider(
    results: list[dict],
    gt_captions: dict,
    sigma: float = 6.0,
    use_length_penalty: bool = True,
) -> dict:
    """
    Compute CIDEr-D scores for original and corrected captions.

    For long-caption pipelines (LLaVA with detailed prompt), pass
    sigma=15 or use_length_penalty=False to avoid the Gaussian penalty
    collapsing the score to 0.
    """
    print("[*] Computing CIDEr scores...")

    # Collect all reference token lists for corpus-level IDF
    all_refs_tokens = []
    for refs in gt_captions.values():
        for ref in refs:
            all_refs_tokens.append(_tokenize(ref))

    doc_freq = _compute_doc_freq(all_refs_tokens)
    num_docs = len(all_refs_tokens)

    # Inspect length distribution to warn the user about penalty collapse
    sample_orig = [_tokenize(r["original_caption"]) for r in results[:20]]
    sample_ref  = []
    for r in results[:20]:
        coco_id = int(r["image_id"].split("_")[-1])
        if coco_id in gt_captions:
            for ref in gt_captions[coco_id]:
                sample_ref.append(_tokenize(ref))
    if sample_orig and sample_ref:
        avg_hyp = sum(len(t) for t in sample_orig) / len(sample_orig)
        avg_ref = sum(len(t) for t in sample_ref)  / len(sample_ref)
        diff = abs(avg_hyp - avg_ref)
        print(f"    avg hypothesis length : {avg_hyp:.1f} tokens")
        print(f"    avg reference length  : {avg_ref:.1f} tokens")
        if use_length_penalty and diff > 3 * sigma:
            penalty_at_diff = math.exp(-(diff ** 2) / (2 * sigma ** 2))
            print(f"    [!] Length gap is {diff:.1f}, much larger than sigma={sigma}.")
            print(f"        Gaussian penalty ≈ {penalty_at_diff:.2e} — scores will collapse to ~0.")
            print(f"        Consider sigma=15 or use_length_penalty=False.")

    before_scores, after_scores = [], []

    for r in results:
        coco_id = int(r["image_id"].split("_")[-1])
        if coco_id not in gt_captions:
            continue

        refs        = gt_captions[coco_id]
        refs_tokens = [_tokenize(ref) for ref in refs]

        hyp_before = _tokenize(r["original_caption"])
        hyp_after  = _tokenize(r["corrected_caption"])

        score_before = _cider_d_score(hyp_before, refs_tokens, doc_freq, num_docs,
                                       sigma=sigma, use_length_penalty=use_length_penalty)
        score_after  = _cider_d_score(hyp_after,  refs_tokens, doc_freq, num_docs,
                                       sigma=sigma, use_length_penalty=use_length_penalty)

        before_scores.append(score_before)
        after_scores.append(score_after)

    avg_before = float(np.mean(before_scores)) if before_scores else 0.0
    avg_after  = float(np.mean(after_scores))  if after_scores  else 0.0

    print(f"[+] CIDEr computed on {len(before_scores)} images.")

    return {
        "before": {"cider": avg_before, "per_image": before_scores},
        "after":  {"cider": avg_after,  "per_image": after_scores},
        "delta":  avg_after - avg_before,
    }


# -- Validation 5: BLEU-4 ------------------------------------------------------

def _bleu_brevity_penalty(hyp_len: int, ref_len: int) -> float:
    if hyp_len >= ref_len:
        return 1.0
    if hyp_len == 0:
        return 0.0
    return math.exp(1 - ref_len / hyp_len)


def _modified_precision(hyp_tokens: list[str], refs_tokens: list[list[str]], n: int) -> tuple[int, int]:
    """Clipped n-gram precision numerator and denominator."""
    hyp_ngrams = _get_ngrams(hyp_tokens, n)
    if not hyp_ngrams:
        return 0, 0
    clipped_count = 0
    for ngram, count in hyp_ngrams.items():
        max_ref_count = max((_get_ngrams(r, n).get(ngram, 0) for r in refs_tokens), default=0)
        clipped_count += min(count, max_ref_count)
    return clipped_count, sum(hyp_ngrams.values())


def _bleu_score(hyp_tokens: list[str], refs_tokens: list[list[str]], max_n: int = 4) -> float:
    """Sentence-level BLEU-N (geometric mean of clipped precisions × BP)."""
    if not hyp_tokens:
        return 0.0
    precisions = []
    for n in range(1, max_n + 1):
        num, denom = _modified_precision(hyp_tokens, refs_tokens, n)
        if denom == 0:
            precisions.append(0.0)
        elif num == 0:
            return 0.0   # any zero precision -> BLEU = 0
        else:
            precisions.append(num / denom)
    log_avg = sum(math.log(p) for p in precisions) / max_n
    ref_len  = min(len(r) for r in refs_tokens)
    bp       = _bleu_brevity_penalty(len(hyp_tokens), ref_len)
    return bp * math.exp(log_avg)


def compute_bleu(results: list[dict], gt_captions: dict, n: int = 4) -> dict:
    """Corpus-level BLEU-N for original and corrected captions."""
    print(f"[*] Computing BLEU-{n} scores...")
    before_scores, after_scores = [], []
    for r in results:
        coco_id = int(r["image_id"].split("_")[-1])
        if coco_id not in gt_captions:
            continue
        refs_tokens = [_tokenize(ref) for ref in gt_captions[coco_id]]
        before_scores.append(_bleu_score(_tokenize(r["original_caption"]),  refs_tokens, n))
        after_scores.append( _bleu_score(_tokenize(r["corrected_caption"]), refs_tokens, n))
    avg_b = float(np.mean(before_scores)) if before_scores else 0.0
    avg_a = float(np.mean(after_scores))  if after_scores  else 0.0
    print(f"[+] BLEU-{n} computed on {len(before_scores)} images.")
    return {
        "n": n,
        "before": avg_b,
        "after":  avg_a,
        "delta":  avg_a - avg_b,
        "per_image_before": before_scores,
        "per_image_after":  after_scores,
    }


# -- Validation 6: METEOR -----------------------------------------------------
# METEOR aligns hypothesis and reference tokens (exact + stem), then computes
# precision, recall, and a fragmentation penalty.

def _stem(word: str) -> str:
    """Minimal suffix-stripping stemmer (Porter-lite)."""
    suffixes = ["ing", "tion", "ness", "ment", "er", "est", "ed", "ly", "es", "s"]
    for suf in suffixes:
        if word.endswith(suf) and len(word) - len(suf) >= 3:
            return word[:-len(suf)]
    return word


def _meteor_score(hyp_tokens: list[str], refs_tokens: list[list[str]],
                  alpha: float = 0.9, beta: float = 3.0, gamma: float = 0.5) -> float:
    """Compute METEOR for one hypothesis against multiple references (best match)."""
    if not hyp_tokens:
        return 0.0

    best = 0.0
    for ref_tokens in refs_tokens:
        # Build alignment: match hyp tokens to ref tokens (exact, then stem)
        ref_available = list(range(len(ref_tokens)))
        matched_hyp   = set()
        matched_ref   = set()

        # Pass 1: exact matches
        for i, hw in enumerate(hyp_tokens):
            for j in ref_available:
                if hw == ref_tokens[j] and j not in matched_ref:
                    matched_hyp.add(i)
                    matched_ref.add(j)
                    break

        # Pass 2: stem matches
        for i, hw in enumerate(hyp_tokens):
            if i in matched_hyp:
                continue
            for j in ref_available:
                if j in matched_ref:
                    continue
                if _stem(hw) == _stem(ref_tokens[j]):
                    matched_hyp.add(i)
                    matched_ref.add(j)
                    break

        m = len(matched_hyp)
        if m == 0:
            continue

        precision = m / len(hyp_tokens)
        recall    = m / len(ref_tokens)
        if precision + recall == 0:
            continue
        f_mean = precision * recall / (alpha * precision + (1 - alpha) * recall)

        # Fragmentation penalty
        chunks = 1
        sorted_hyp = sorted(matched_hyp)
        sorted_ref = sorted(matched_ref)
        for k in range(1, len(sorted_hyp)):
            if sorted_hyp[k] != sorted_hyp[k-1] + 1 or sorted_ref[k] != sorted_ref[k-1] + 1:
                chunks += 1
        penalty = gamma * (chunks / m) ** beta
        score   = f_mean * (1 - penalty)
        best    = max(best, score)
    return best


def compute_meteor(results: list[dict], gt_captions: dict) -> dict:
    """Corpus-level METEOR for original and corrected captions."""
    print("[*] Computing METEOR scores...")
    before_scores, after_scores = [], []
    for r in results:
        coco_id = int(r["image_id"].split("_")[-1])
        if coco_id not in gt_captions:
            continue
        refs_tokens = [_tokenize(ref) for ref in gt_captions[coco_id]]
        before_scores.append(_meteor_score(_tokenize(r["original_caption"]),  refs_tokens))
        after_scores.append( _meteor_score(_tokenize(r["corrected_caption"]), refs_tokens))
    avg_b = float(np.mean(before_scores)) if before_scores else 0.0
    avg_a = float(np.mean(after_scores))  if after_scores  else 0.0
    print(f"[+] METEOR computed on {len(before_scores)} images.")
    return {
        "before": avg_b,
        "after":  avg_a,
        "delta":  avg_a - avg_b,
        "per_image_before": before_scores,
        "per_image_after":  after_scores,
    }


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
    parser.add_argument("--cider-length-penalty", action="store_true",
                        help="Enable Gaussian length penalty in CIDEr "
                             "(turn ON only if hyp/ref have similar lengths)")
    parser.add_argument("--cider-sigma", type=float, default=6.0,
                        help="Sigma for CIDEr length penalty (only used if "
                             "--cider-length-penalty is set)")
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
    if not CAP_ANN.exists():
        print(f"[!] COCO caption annotations not found: {CAP_ANN}")
        print(f"    CIDEr cannot be computed without captions_val2017.json.")
        return

    print(f"[*] Loading results from {results_path}...")
    with open(results_path, "r") as f:
        results = json.load(f)
    print(f"[+] Loaded {len(results)} pipeline results.\n")

    gt_objects, gt_captions, _coco_class_names = load_coco_gt()

    yolo_eval     = validate_yolo(results, gt_objects)
    pipeline_eval = validate_pipeline_decisions(results, gt_objects)
    chair         = compute_chair(results, gt_objects)
    cider         = compute_cider(
        results, gt_captions,
        sigma=args.cider_sigma,
        use_length_penalty=args.cider_length_penalty,
    )
    bleu   = compute_bleu(results, gt_captions, n=4)
    meteor = compute_meteor(results, gt_captions)

    print_yolo_report(yolo_eval)
    print_pipeline_report(pipeline_eval)
    print_chair_report(chair)
    print_cider_report(cider)
    print_bleu_meteor_report(bleu, meteor)

    plot_gt_validation(yolo_eval, pipeline_eval, chair, cider, bleu, meteor,
                       fig_name=args.figure_name)

    full_report = {
        "source_results":     str(results_path),
        "yolo_quality":       {k: v for k, v in yolo_eval.items() if k != "per_image"},
        "pipeline_decisions": {k: v for k, v in pipeline_eval.items()
                               if k not in ("false_positives", "false_negatives", "true_positives")},
        "chair_metric":       chair,
        "cider_metric": {
            "before": cider["before"]["cider"],
            "after":  cider["after"]["cider"],
            "delta":  cider["delta"],
            "use_length_penalty": args.cider_length_penalty,
            "sigma": args.cider_sigma,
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