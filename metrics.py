"""
metrics.py
----------
Single source of truth for every evaluation number in this repo.

* CHAIR (Rohrbach et al., 2018) over all 80 MS-COCO categories
* Mapping free-text nouns to COCO categories (synonyms, plurals, two-word names)
* Standard caption metrics (BLEU-4, METEOR, CIDEr-D) via the official
  ``pycocoevalcap`` toolkit, so the numbers are comparable to the literature

All analysis scripts import from here, so CHAIR is computed the same way everywhere.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

# -- COCO vocabulary -----------------------------------------------------------

COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
]

# Single-word synonyms -> COCO category. Every class name also maps to itself
# (added below), so only extra words are listed here.
SYNONYMS = {
    "person":        {"man", "woman", "boy", "girl", "child", "people", "player",
                      "rider", "athlete", "pedestrian", "kid", "adult"},
    "bicycle":       {"bike", "cycle"},
    "car":           {"vehicle", "automobile", "sedan"},
    "motorcycle":    {"motorbike", "scooter"},
    "airplane":      {"plane", "aircraft", "jet", "aeroplane"},
    "train":         {"locomotive"},
    "truck":         {"lorry", "pickup"},
    "boat":          {"ship", "vessel"},
    "couch":         {"sofa", "settee"},
    "tv":            {"television", "monitor", "screen"},
    "cell phone":    {"phone", "smartphone", "mobile", "cellphone"},
    "dining table":  {"table", "desk"},
    "potted plant":  {"plant", "flower", "pot"},
    "hot dog":       {"hotdog", "sausage"},
    "sports ball":   {"ball", "football", "basketball"},
    "tennis racket": {"racket"},
    "baseball bat":  {"bat"},
    "baseball glove": {"glove", "mitt"},
    "wine glass":    {"glass", "goblet"},
    "teddy bear":    {"teddy"},          # plain "bear" is the animal class
    "donut":         {"doughnut"},
    "refrigerator":  {"fridge"},
    "skis":          {"ski"},
}

# Multi-word phrases (class names and a few spelling variants).
PHRASES = {name: name for name in COCO_CLASSES if " " in name}
PHRASES.update({
    "soccer ball": "sports ball", "hair dryer": "hair drier",
    "teddy bears": "teddy bear", "hot dogs": "hot dog",
    "wine glasses": "wine glass", "cell phones": "cell phone",
    "traffic lights": "traffic light", "stop signs": "stop sign",
    "potted plants": "potted plant", "tennis rackets": "tennis racket",
})

IRREGULAR_PLURALS = {
    "people": "people", "men": "man", "women": "woman", "children": "child",
    "mice": "mouse", "knives": "knife", "kids": "kid",
}

WORD_TO_CLASS: dict[str, str] = {}
for _cls in COCO_CLASSES:
    if " " not in _cls:
        WORD_TO_CLASS[_cls] = _cls
for _cls, _words in SYNONYMS.items():
    for _w in _words:
        WORD_TO_CLASS.setdefault(_w, _cls)


def _singular_candidates(word: str) -> list[str]:
    cands = [word]
    if word in IRREGULAR_PLURALS:
        cands.append(IRREGULAR_PLURALS[word])
    if word.endswith("es"):
        cands.append(word[:-2])
    if word.endswith("s") and not word.endswith("ss"):
        cands.append(word[:-1])
    return cands


def word_to_class(word: str) -> str | None:
    """Map one lowercase word (singular or plural) to a COCO class, or None."""
    for cand in _singular_candidates(word):
        if cand in WORD_TO_CLASS:
            return WORD_TO_CLASS[cand]
    return None


def canonicalize(noun: str) -> str | None:
    """Map a noun or short noun phrase (e.g. from spaCy or YOLO) to a COCO class."""
    noun = noun.lower().strip()
    if noun in PHRASES:
        return PHRASES[noun]
    if noun in COCO_CLASSES:
        return noun
    if " " in noun:                      # "red car" -> head noun "car"
        noun = noun.split()[-1]
    return word_to_class(noun)


_TOKEN = re.compile(r"[a-z]+|[^a-z\s]")

# Context rules for words that are usually NOT the COCO object in detailed captions.
NON_OBJECT_PHRASES = {"magnifying glass", "magnifying glasses"}
_CLOTHING = {"shirt", "hat", "cap", "jacket", "sweater", "suit", "coat", "tie", "scarf", "helmet"}
_EYEWEAR_PREV = {"wearing", "wears", "wore", "his", "her", "their"}


# Words after "orange" that show it is the fruit ("an orange on the plate"),
# as opposed to a colour ("orange cones", "orange and white cat").
_ORANGE_FRUIT_NEXT = {
    "on", "in", "at", "next", "near", "beside", "behind", "with", "from", "to",
    "is", "are", "was", "sits", "sitting", "lies", "lying", "here", "there",
    "that", "which", "slice", "slices", "wedge", "wedges", "half", "halves",
    "peel", "peels", "segments",
}


def _is_eyewear(toks: list[str], i: int) -> bool:
    """'wearing glasses', 'a hat and glasses' -> spectacles, not a wine glass."""
    if toks[i] != "glasses":
        return False
    prev = toks[i - 1] if i >= 1 else ""
    prev2 = toks[i - 2] if i >= 2 else ""
    return prev in _EYEWEAR_PREV or (prev == "and" and prev2 in _CLOTHING)


def coco_mentions(caption: str) -> set[str]:
    """
    COCO classes mentioned in a caption.

    * two-word class names are matched first and consume both tokens, so
      "hot dog" is not also counted as "dog" and "teddy bear" not as "bear"
    * "orange" counts as the fruit when used as a noun ("oranges", "an orange
      on the plate"), not as a colour ("an orange shirt", "orange and white")
    * "glasses" worn by a person and "magnifying glass" are not wine glasses
    """
    toks = _TOKEN.findall(caption.lower())
    found: set[str] = set()
    i = 0
    while i < len(toks):
        if i + 1 < len(toks):
            two = f"{toks[i]} {toks[i + 1]}"
            if two in NON_OBJECT_PHRASES:
                i += 2
                continue
            if two in PHRASES:
                found.add(PHRASES[two])
                i += 2
                continue
        tok = toks[i]
        if _is_eyewear(toks, i):
            i += 1
            continue
        if tok == "orange":
            nxt = toks[i + 1] if i + 1 < len(toks) else ""
            if nxt.isalpha() and nxt not in _ORANGE_FRUIT_NEXT:   # "orange cones"
                i += 1
                continue
        cls = word_to_class(tok) if tok.isalpha() else None
        if cls:
            found.add(cls)
        i += 1
    return found


# -- Ground truth ----------------------------------------------------------------

def coco_id(result: dict) -> int:
    return int(str(result["image_id"]).split("_")[-1])


def load_gt_objects(instances_json: str | Path) -> dict[int, set[str]]:
    """image_id -> set of COCO class names annotated in the image."""
    with open(instances_json) as f:
        inst = json.load(f)
    cats = {c["id"]: c["name"].lower() for c in inst["categories"]}
    assert set(cats.values()) == set(COCO_CLASSES), "unexpected COCO category list"
    gt: dict[int, set[str]] = defaultdict(set)
    for ann in inst["annotations"]:
        gt[ann["image_id"]].add(cats[ann["category_id"]])
    return dict(gt)


def gt_captions_from_results(results: list[dict]) -> dict[int, list[str]]:
    """Reference captions are stored with every result record by pipeline.py."""
    return {coco_id(r): list(r["gt_captions"]) for r in results if r.get("gt_captions")}


# -- CHAIR -------------------------------------------------------------------------

def chair(results: list[dict], gt_objects: dict[int, set[str]], field: str) -> dict:
    """
    CHAIR_i = hallucinated object mentions / all object mentions
    CHAIR_s = captions with >= 1 hallucinated object / all captions
    Mentions are counted once per caption and class.
    """
    mentioned = hallucinated = captions = halluc_captions = 0
    per_image = {}
    for r in results:
        cid = coco_id(r)
        if cid not in gt_objects:
            continue
        objs = coco_mentions(r[field])
        bad = objs - gt_objects[cid]
        captions += 1
        mentioned += len(objs)
        hallucinated += len(bad)
        halluc_captions += bool(bad)
        per_image[cid] = sorted(bad)
    return {
        "CHAIR_i": hallucinated / mentioned if mentioned else 0.0,
        "CHAIR_s": halluc_captions / captions if captions else 0.0,
        "mentioned": mentioned,
        "hallucinated": hallucinated,
        "captions": captions,
        "halluc_captions": halluc_captions,
        "per_image": per_image,
    }


def chair_summary(c: dict) -> dict:
    return {k: v for k, v in c.items() if k != "per_image"}


# -- Standard caption metrics --------------------------------------------------------

def caption_metrics(results: list[dict], field: str,
                    gt_captions: dict[int, list[str]] | None = None) -> dict:
    """BLEU-4, METEOR and CIDEr-D from the official COCO caption toolkit."""
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider
    from pycocoevalcap.meteor.meteor import Meteor
    from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer

    gt_captions = gt_captions or gt_captions_from_results(results)
    gts, res = {}, {}
    for r in results:
        cid = coco_id(r)
        if cid in gt_captions and gt_captions[cid]:
            gts[cid] = [{"caption": c} for c in gt_captions[cid]]
            res[cid] = [{"caption": r[field]}]
    tok = PTBTokenizer()
    gts, res = tok.tokenize(gts), tok.tokenize(res)
    bleu, _ = Bleu(4).compute_score(gts, res, verbose=0)
    meteor, _ = Meteor().compute_score(gts, res)
    cider, _ = Cider().compute_score(gts, res)
    return {"BLEU-4": bleu[3], "METEOR": meteor, "CIDEr": cider, "n_images": len(res)}
