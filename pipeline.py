"""
Detector-Guided Caption Verification (DGCV) Pipeline
-----------------------------------------------------
Generates sample outputs for report/presentation use.

Pipeline:
  1. Load image
  2. Generate caption via LLaVA-1.5-7B (4-bit quantized)
  3. Extract object nouns from caption using spaCy
  4. Detect objects in image using YOLOv10
  5. Cross-validate: flag nouns not confirmed by YOLO
  6. Correct caption via constrained re-prompting
  7. Save visual comparison figure
"""

import os
import re
import json
import time
import random
import argparse
import torch
import spacy
import numpy as np
import matplotlib
matplotlib.use("Agg")   # non-interactive backend — no tkinter, no GUI thread issues
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from PIL import Image
from pathlib import Path
from ultralytics import YOLO
from transformers import (
    LlavaForConditionalGeneration,
    AutoProcessor,
    BitsAndBytesConfig,
    InstructBlipProcessor,
    InstructBlipForConditionalGeneration,
    AutoImageProcessor,
    RTDetrForObjectDetection,
)

# -- Configuration --------------------------------------------------------------

OUTPUT_DIR  = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

COCO_DIR        = Path("coco2017")
COCO_IMAGES_DIR = COCO_DIR  / "val2017"
COCO_ANN_FILE   = COCO_DIR / "annotations" / "instances_val2017.json"

NUM_SAMPLES = 50          # How many images to sample from COCO val2017
RANDOM_SEED = 42          # For reproducibility

YOLO_CONFIDENCE_THRESHOLD = 0.20
LLAVA_MODEL_ID        = "llava-hf/llava-1.5-7b-hf"
INSTRUCTBLIP_MODEL_ID = "Salesforce/instructblip-vicuna-7b"
YOLO_MODEL_ID         = "yolov10m.pt"
RTDETR_MODEL_ID       = "PekingU/rtdetr_r50vd_coco_o365"

DETAIL_PROMPT = (
    "Describe this image in detail, including all objects, "
    "their colors, positions, and the overall scene context. "
    "Write at least 3 sentences."
)


# -- Model Loading --------------------------------------------------------------

def _bnb_config():
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
    )


def load_llava(model_id: str = LLAVA_MODEL_ID):
    """Load LLaVA-1.5-7B with 4-bit quantization."""
    print(f"[*] Loading LLaVA ({model_id}, 4-bit quantized)...")
    processor = AutoProcessor.from_pretrained(model_id)
    model = LlavaForConditionalGeneration.from_pretrained(
        model_id,
        quantization_config=_bnb_config(),
        device_map="auto",
        low_cpu_mem_usage=True,
    )
    model.eval()
    print("[+] LLaVA loaded.\n")
    return model, processor


def load_instructblip(model_id: str = INSTRUCTBLIP_MODEL_ID):
    """Load InstructBLIP-Vicuna-7B with 4-bit quantization."""
    print(f"[*] Loading InstructBLIP ({model_id}, 4-bit quantized)...")
    processor = InstructBlipProcessor.from_pretrained(model_id)
    model = InstructBlipForConditionalGeneration.from_pretrained(
        model_id,
        quantization_config=_bnb_config(),
        device_map="auto",
        low_cpu_mem_usage=True,
    )
    model.eval()
    print("[+] InstructBLIP loaded.\n")
    return model, processor


def load_vlm(model_name: str):
    """Unified loader — returns (model, processor, model_name)."""
    if model_name == "llava":
        model, processor = load_llava()
    elif model_name == "instructblip":
        model, processor = load_instructblip()
    else:
        raise ValueError(f"Unknown model: {model_name}. Choose 'llava' or 'instructblip'.")
    return model, processor


def load_yolo(model_id: str = YOLO_MODEL_ID):
    """Load YOLOv10 object detector."""
    print("[*] Loading YOLOv10...")
    model = YOLO(model_id)
    print("[+] YOLOv10 loaded.\n")
    return model


def load_spacy():
    """Load spaCy English model for noun extraction."""
    print("[*] Loading spaCy...")
    try:
        nlp = spacy.load("en_core_web_sm")
    except OSError:
        print("    spaCy model not found. Run: python -m spacy download en_core_web_sm")
        raise
    print("[+] spaCy loaded.\n")
    return nlp


# -- Image Loading --------------------------------------------------------------

def load_image_from_path(path: str) -> Image.Image:
    return Image.open(path).convert("RGB")


def sample_coco_images(num_samples: int = NUM_SAMPLES, seed: int = RANDOM_SEED) -> list[dict]:
    """
    Randomly sample images from the local COCO val2017 dataset.
    Also loads GT captions for each sampled image, if available.
    Returns a list of dicts with keys: id, path, file_name, coco_id, gt_captions.
    """
    print(f"[*] Loading COCO annotations from {COCO_ANN_FILE}...")
    with open(COCO_ANN_FILE, "r") as f:
        annotations = json.load(f)

    # Try to load GT captions (optional — skip silently if missing)
    cap_ann_file = COCO_ANN_FILE.parent / "captions_val2017.json"
    gt_caption_lookup = {}
    if cap_ann_file.exists():
        with open(cap_ann_file, "r") as f:
            cap_data = json.load(f)
        for ann in cap_data["annotations"]:
            gt_caption_lookup.setdefault(ann["image_id"], []).append(ann["caption"])

    images = annotations["images"]
    random.seed(seed)
    sampled = random.sample(images, min(num_samples, len(images)))

    result = []
    for img_info in sampled:
        img_path = COCO_IMAGES_DIR / img_info["file_name"]
        if img_path.exists():
            result.append({
                "id":          f"coco_{img_info['id']:012d}",
                "path":        str(img_path),
                "file_name":   img_info["file_name"],
                "coco_id":     img_info["id"],
                "gt_captions": gt_caption_lookup.get(img_info["id"], []),
            })
        else:
            print(f"    [!] Image not found, skipping: {img_path}")

    print(f"[+] Sampled {len(result)} images from COCO val2017.\n")
    return result


# -- Step 1: Caption Generation -------------------------------------------------

def generate_caption(image: Image.Image, model, processor,
                     model_name: str = "llava",
                     max_tokens: int = 100) -> str:
    """
    Generate a detailed image caption.
    Handles both LLaVA (chat-template prompt) and InstructBLIP (plain text prompt).
    """
    if model_name == "llava":
        prompt = f"USER: <image>\n{DETAIL_PROMPT}\nASSISTANT:"
        inputs = processor(text=prompt, images=image,
                           return_tensors="pt").to(model.device)
        with torch.no_grad():
            output_ids = model.generate(**inputs, max_new_tokens=max_tokens,
                                        do_sample=False)
        full = processor.decode(output_ids[0], skip_special_tokens=True)
        # Extract only the ASSISTANT reply — strip everything before it
        if "ASSISTANT:" in full:
            caption = full.split("ASSISTANT:")[-1].strip()
        else:
            # Fallback: strip the prompt prefix manually
            caption = full.replace(DETAIL_PROMPT, "").strip()

    elif model_name == "instructblip":
        inputs = processor(images=image, text=DETAIL_PROMPT,
                        return_tensors="pt").to(model.device)
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=False,
                num_beams=1,
            )
        full = processor.decode(output_ids[0], skip_special_tokens=True).strip()
        # InstructBLIP often prepends the prompt in its output — strip it
        if full.startswith(DETAIL_PROMPT):
            caption = full[len(DETAIL_PROMPT):].strip()
        else:
            caption = full

    else:
        raise ValueError(f"Unknown model_name: {model_name}")

    return _clean_caption(caption)


def _clean_caption(text: str) -> str:
    """
    Post-process a VLM caption to fix common linguistic issues:
      - Capitalize first letter
      - Truncate after the last complete sentence (removes trailing fragments)
      - Remove dangling prepositions/articles before the final period
      - Ensure the caption ends with a period
      - Collapse multiple spaces
    """
    import re as _re
    text = text.strip()
    if not text:
        return text

    # Capitalize first character
    text = text[0].upper() + text[1:]

    # Truncate at the last sentence-ending punctuation if it's well into the text
    last_end = max(text.rfind("."), text.rfind("!"), text.rfind("?"))
    if last_end > len(text) * 0.4:
        text = text[: last_end + 1].strip()
    else:
        # Remove dangling prep/article at the very end before adding period
        text = _re.sub(
            r"\s+\b(on|in|at|with|by|near|beside|holding|and|of|for|from|a|an|the)\s*$",
            "", text, flags=_re.IGNORECASE
        ).strip()
        text += "."

    # Collapse multiple spaces / newlines
    text = _re.sub(r"\s{2,}", " ", text)
    return text


# -- Step 2: Noun Extraction ----------------------------------------------------

# -- YOLO COCO-80 Detectable Classes -------------------------------------------
# Only nouns that map to one of these classes should be cross-validated.
# Everything else (locations, abstract nouns, scene words) is left untouched.
YOLO_DETECTABLE = {
    "person", "man", "woman", "boy", "girl", "child", "people", "player",
    "rider", "athlete", "pedestrian",
    "bicycle", "bike", "cycle",
    "car", "vehicle", "automobile", "sedan", "taxi", "cab",
    "motorcycle", "motorbike", "scooter",
    "airplane", "plane", "aircraft", "jet",
    "bus", "truck", "lorry", "pickup",
    "train", "locomotive",
    "boat", "ship", "vessel",
    "traffic light", "fire hydrant", "stop sign", "parking meter",
    "bench", "seat",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant",
    "bear", "zebra", "giraffe",
    "backpack", "bag", "umbrella", "handbag", "purse", "suitcase",
    "tie", "frisbee", "skis", "snowboard", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl",
    "banana", "apple", "sandwich", "orange", "broccoli", "carrot",
    "hot dog", "hotdog", "pizza", "donut", "cake",
    "chair", "couch", "sofa", "table", "desk",
    "potted plant", "plant", "flower",
    "bed", "toilet", "tv", "television", "monitor", "screen",
    "laptop", "computer", "mouse", "remote", "keyboard",
    "cell phone", "phone", "smartphone", "mobile",
    "microwave", "oven", "toaster", "sink", "refrigerator", "fridge",
    "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
}

# Common non-object words that sneak in as nouns
STOPWORD_NOUNS = {
    # Generic scene words
    "image", "photo", "picture", "scene", "view", "shot",
    "background", "foreground", "area", "top", "bottom",
    "side", "way", "lot", "number", "type", "kind", "part",
    "group", "set", "pair", "row", "line", "light", "shadow",
    # Words that leak from the detail prompt itself
    "object", "color", "position", "detail", "context",
    "sentence", "presence", "session", "match", "game",
    "practice", "participant", "participation", "activity",
}

def extract_object_nouns(caption: str, nlp) -> list[str]:
    """
    Extract candidate object nouns from a caption using spaCy dependency parsing.

    Filters out:
      - Nouns that are adjective modifiers of another noun
        (e.g. "orange wall" -> discard "orange", keep "wall")
      - Nouns that are compound modifiers
        (e.g. "adult giraffe" -> discard "adult", keep "giraffe")
      - Nouns that are attribute modifiers (amod/nmod head)
      - Stopword nouns and generic scene words
    """
    doc = nlp(caption.lower())
    
    # Collect all tokens that are functioning as modifiers of another noun
    modifier_ids = set()
    for token in doc:
        if token.dep_ in ("amod", "compound", "nmod", "nummod", "quantmod"):
            # This token is modifying its head — not a standalone object
            modifier_ids.add(token.i)

    nouns = []
    for token in doc:
        if token.pos_ not in ("NOUN", "PROPN"):
            continue
        if token.is_stop:
            continue
        if token.i in modifier_ids:
            continue   # skip "orange" in "orange wall", "adult" in "adult giraffe"
        lemma = token.lemma_.strip()
        if len(lemma) <= 2:
            continue
        if lemma in STOPWORD_NOUNS:
            continue
        nouns.append(lemma)

    return list(set(nouns))


def load_rtdetr(model_id: str = RTDETR_MODEL_ID):
    """Load RT-DETR object detector."""
    print(f"[*] Loading RT-DETR ({model_id})...")
    image_processor = AutoImageProcessor.from_pretrained(model_id)
    model = RTDetrForObjectDetection.from_pretrained(
        model_id, torch_dtype=torch.float16, device_map="auto",
    )
    model.eval()
    print("[+] RT-DETR loaded.\n")
    return model, image_processor


# -- Step 3: Object Detection ---------------------------------------------------

def _detect_yolo(image: Image.Image, yolo_model, conf: float) -> dict:
    results = yolo_model(image, conf=conf, verbose=False)[0]
    labels  = [results.names[int(c)].lower() for c in results.boxes.cls]
    boxes   = results.boxes.xyxy.cpu().numpy().tolist()
    scores  = results.boxes.conf.cpu().numpy().tolist()
    return {"labels": labels, "boxes": boxes, "scores": scores}


def _detect_rtdetr(image: Image.Image, rtdetr_model, rtdetr_proc, conf: float) -> dict:
    inputs = rtdetr_proc(images=image, return_tensors="pt")
    inputs = {k: v.to(rtdetr_model.device,
                       dtype=torch.float16 if v.dtype == torch.float32 else v.dtype)
              for k, v in inputs.items()}
    with torch.no_grad():
        outputs = rtdetr_model(**inputs)
    target_sizes = torch.tensor([image.size[::-1]])
    res    = rtdetr_proc.post_process_object_detection(
        outputs, threshold=conf, target_sizes=target_sizes
    )[0]
    labels = [rtdetr_model.config.id2label[l.item()].lower() for l in res["labels"]]
    boxes  = res["boxes"].cpu().numpy().tolist()
    scores = res["scores"].cpu().numpy().tolist()
    return {"labels": labels, "boxes": boxes, "scores": scores}


def detect_objects(image: Image.Image, models_dict: dict,
                   conf: float = YOLO_CONFIDENCE_THRESHOLD) -> dict:
    """
    Run object detection. Mode is determined by models_dict["detector"]:
      "yolo"     — YOLOv10 only
      "rtdetr"   — RT-DETR only
      "ensemble" — union of both (higher recall, more objects kept)
    """
    detector = models_dict.get("detector", "yolo")
    yolo     = models_dict.get("yolo")

    if detector == "yolo":
        return _detect_yolo(image, yolo, conf)

    rtdetr_model = models_dict.get("rtdetr_model")
    rtdetr_proc  = models_dict.get("rtdetr_proc")

    if detector == "rtdetr":
        return _detect_rtdetr(image, rtdetr_model, rtdetr_proc, conf)

    # ensemble: merge both
    yolo_det   = _detect_yolo(image, yolo, conf)
    rtdetr_det = _detect_rtdetr(image, rtdetr_model, rtdetr_proc, conf)
    return {
        "labels": yolo_det["labels"] + rtdetr_det["labels"],
        "boxes":  yolo_det["boxes"]  + rtdetr_det["boxes"],
        "scores": yolo_det["scores"] + rtdetr_det["scores"],
    }


# -- Step 4: Cross-Validation ---------------------------------------------------

# Manual synonym/hypernym mapping for common mismatches between YOLO classes and caption nouns
SYNONYM_MAP = {
    "person": {"man", "woman", "boy", "girl", "child", "people", "player",
                "rider", "athlete", "pedestrian", "kid", "adult", "individual"},
    "car":    {"vehicle", "automobile", "sedan", "cab", "taxi"},
    "truck":  {"vehicle", "lorry", "pickup"},
    "motorcycle": {"motorbike", "bike", "scooter"},
    "bicycle":    {"bike", "cycle"},
    "airplane":   {"plane", "aircraft", "jet"},
    "couch":      {"sofa", "settee"},
    "tv":         {"television", "monitor", "screen", "display"},
    "cell phone": {"phone", "smartphone", "mobile"},
    "dining table": {"table", "desk"},
    "potted plant": {"plant", "flower", "pot"},
    "hot dog":    {"hotdog", "sausage"},
    "sports ball": {"ball", "football", "basketball", "soccer ball"},
    "tennis racket": {"racket", "raquet"},
    "baseball bat":  {"bat"},
    "baseball glove": {"glove", "mitt"},
    "wine glass":    {"glass", "goblet"},
    "teddy bear":    {"teddy", "bear"},
    "hair drier":    {"hairdryer", "dryer", "blower"},
    "fire hydrant":  {"hydrant"},
    "traffic light": {"light", "signal"},
    "stop sign":     {"sign"},
    "parking meter": {"meter"},
}

def _normalize(s: str) -> str:
    """Normalize a label/noun for comparison: lowercase, strip, replace _ with space."""
    return s.lower().strip().replace("_", " ")


def _noun_is_detected(noun: str, detected_labels: list[str]) -> tuple[bool, str]:
    """
    Check if a noun is covered by detected labels.

    Returns (matched, match_type) where match_type is one of:
      "exact", "multiword", "synonym", "wordnet", "none"
    """
    noun = _normalize(noun)
    detected_norm = [_normalize(l) for l in detected_labels]

    # 1. Exact match
    if noun in detected_norm:
        return True, "exact"

    # 2. Multi-word label parsing — "racket" matches "tennis racket"
    for det_label in detected_norm:
        if " " in det_label:
            parts = det_label.split()
            if noun in parts:
                return True, "multiword"

    # 3. Synonym map — forward
    for det_label, synonyms in SYNONYM_MAP.items():
        det_label_n = _normalize(det_label)
        if noun in synonyms and det_label_n in detected_norm:
            return True, "synonym"
        # Also match against parts of multi-word detected labels
        for d in detected_norm:
            if " " in d and det_label_n in d.split() and noun in synonyms:
                return True, "synonym"

    # 4. Synonym map — reverse
    for det_label in detected_norm:
        key = det_label
        if key in SYNONYM_MAP and noun in SYNONYM_MAP[key]:
            return True, "synonym"

    # 5. WordNet semantic similarity fallback
    if _WORDNET_AVAILABLE:
        for det_label in detected_norm:
            label_key = det_label.split()[-1] if " " in det_label else det_label
            sim = _compute_wordnet_similarity(noun, label_key)
            if sim >= WORDNET_SIM_THRESHOLD:
                return True, "wordnet"

    return False, "none"


# -- WordNet semantic similarity (soft matching) --------------------------------
# Catches cases like "couch" ↔ "sofa", "kid" ↔ "child", "purse" ↔ "handbag"
# that the manual SYNONYM_MAP misses.

_WORDNET_AVAILABLE = False
WORDNET_SIM_THRESHOLD = 0.50   # path_similarity — higher = stricter

try:
    import nltk
    from nltk.corpus import wordnet as wn
    try:
        wn.synsets("test")
        _WORDNET_AVAILABLE = True
    except LookupError:
        print("[*] Downloading WordNet corpus (one-time)...")
        nltk.download("wordnet", quiet=True)
        nltk.download("omw-1.4", quiet=True)
        _WORDNET_AVAILABLE = True
        print("[+] WordNet ready.")
except ImportError:
    print("[!] nltk not installed — WordNet semantic matching disabled.")
    print("    pip install nltk  (optional but recommended)")


def _compute_wordnet_similarity(word_a: str, word_b: str) -> float:
    """Max path similarity between noun synsets of word_a and word_b."""
    if not _WORDNET_AVAILABLE:
        return 0.0
    try:
        synsets_a = wn.synsets(word_a, pos=wn.NOUN)
        synsets_b = wn.synsets(word_b, pos=wn.NOUN)
    except Exception:
        return 0.0
    if not synsets_a or not synsets_b:
        return 0.0
    best = 0.0
    for sa in synsets_a[:3]:
        for sb in synsets_b[:3]:
            try:
                sim = sa.path_similarity(sb) or 0.0
                best = max(best, sim)
            except Exception:
                continue
    return best


def cross_validate(caption_nouns: list[str], detected_labels: list[str]) -> dict:
    """
    Cross-validate caption nouns against detector output.

    Each detectable noun falls into one of three buckets:
      - confirmed     : directly or semantically matched by YOLO
      - hallucinated  : detectable class, but NOT found by YOLO
      - non_detectable: outside YOLO's class space (scene/location words)

    The `match_details` field records HOW each confirmed noun was matched
    (exact / multiword / synonym / wordnet) — useful for debugging and
    for reporting the effectiveness of each matching layer.
    """
    confirmed       = []
    hallucinated    = []
    non_detectable  = []
    match_details   = {}

    for noun in caption_nouns:
        noun_norm = _normalize(noun)

        # Is this noun something YOLO could, in principle, detect?
        is_detectable = (
            noun_norm in YOLO_DETECTABLE
            or any(noun_norm in s for s in SYNONYM_MAP.values())
        )

        if not is_detectable:
            non_detectable.append(noun)
            continue

        matched, match_type = _noun_is_detected(noun, detected_labels)
        if matched:
            confirmed.append(noun)
            match_details[noun] = match_type
        else:
            hallucinated.append(noun)

    return {
        "confirmed":      confirmed,
        "non_detectable": non_detectable,
        "hallucinated":   hallucinated,
        "match_details":  match_details,
    }


# -- Step 5: Caption Correction -------------------------------------------------

def correct_caption(
    image: Image.Image,
    original_caption: str,
    hallucinated_nouns: list[str],
    model,
    processor,
    model_name: str = "llava",
    max_retries: int = 2,
) -> dict:
    """
    Re-prompt the VLM to regenerate the caption while explicitly avoiding
    the hallucinated objects. If the model re-introduces them, retry up
    to `max_retries` times. As a final fallback, strip the offending
    words post-hoc.

    Returns a dict:
      {
        "caption":     <final corrected caption>,
        "outcome":     "reprompt_success" | "strip_fallback" | "no_correction",
        "attempts":    <int, number of model generations performed>,
        "strip_used":  <bool>,
      }
    """
    if not hallucinated_nouns:
        return {"caption": original_caption, "outcome": "no_correction",
                "attempts": 0, "strip_used": False}

    def _still_contains_hallucinations(text: str) -> list[str]:
        text_lower = text.lower()
        return [n for n in hallucinated_nouns
                if re.search(rf"\b{re.escape(n)}\b", text_lower)]

    avoid_str = ", ".join(hallucinated_nouns)

    def _build_prompt(extra: str = "") -> str:
        if model_name == "llava":
            base = (
                f"An object detector was run on this image. The detector did NOT find "
                f"the following objects: [{avoid_str}].\n"
                f"{extra}"
                f"Describe this image in detail, including all objects, "
                f"their colors, positions, and the overall scene context. "
                f"Write at least 3 sentences.\n"
                f"STRICT RULES:\n"
                f"1. Do NOT use the words: {avoid_str}.\n"
                f"2. Do NOT use synonyms of those words.\n"
                f"3. Only describe objects and scenery that are actually visible."
            )
            return f"USER: <image>\n{base}\nASSISTANT:"
        else:
            # InstructBLIP requires short, direct prompts.
            # Long STRICT RULES format causes the model to emit EOS immediately
            # (generating nothing), so we use a concise instruction instead.
            extra_note = (
                f"You previously mentioned {avoid_str} by mistake. " if extra else ""
            )
            return (
                f"Describe this image carefully. "
                f"{extra_note}"
                f"Do not mention {avoid_str} as these objects are not in the image. "
                f"Describe the visible objects, their colors, positions and the overall scene."
            )

    def _run_model(prompt_text: str) -> str:
        if model_name == "llava":
            inputs = processor(text=prompt_text, images=image,
                               return_tensors="pt").to(model.device)
        else:
            inputs = processor(images=image, text=prompt_text,
                               return_tensors="pt").to(model.device)
        with torch.no_grad():
            output_ids = model.generate(**inputs, max_new_tokens=100,
                                        do_sample=False)
        full = processor.decode(output_ids[0], skip_special_tokens=True)
        if model_name == "llava" and "ASSISTANT:" in full:
            return full.split("ASSISTANT:")[-1].strip()
        if full.strip().startswith(prompt_text.strip()[:30]):
            return full[len(prompt_text):].strip()

        return full.strip()
    

    corrected      = original_caption
    prompt         = _build_prompt()
    last_candidate = None
    attempts       = 0


    for attempt in range(max_retries + 1):
        candidate = _run_model(prompt)
        attempts += 1
        print(f"  [DEBUG] {model_name.upper()} candidate (attempt {attempt}): '{candidate[:60]}'")

        if not candidate or len(candidate.split()) < 3:
            break
        if candidate == last_candidate:
            break
        last_candidate = candidate

        candidate = _clean_caption(candidate)
        still_bad = _still_contains_hallucinations(candidate)
        if not still_bad:
            # REAL reprompt success — model removed the flagged words
            return {"caption": candidate, "outcome": "reprompt_success",
                    "attempts": attempts, "strip_used": False}

        corrected = candidate
        prompt = _build_prompt(
            extra=f"Your previous description still mentioned: {', '.join(still_bad)}. "
                  f"These are NOT in the image.\n"
        )

    # Reached max retries without success -> strip fallback
    stripped = _clean_caption(
        _strip_hallucinated_words(corrected, hallucinated_nouns)
    )
    return {"caption": stripped, "outcome": "strip_fallback",
            "attempts": attempts, "strip_used": True}


def _strip_hallucinated_words(caption: str, bad_nouns: list[str]) -> str:
    """
    Post-hoc cleanup — remove hallucinated nouns and surrounding dangling
    phrases (articles, prepositions, adjectives) to keep the caption readable.
    Used only when re-prompting fails after all retries.
    """
    cleaned = caption

    for noun in bad_nouns:
        # Remove noun phrases like "holding a tennis racket", "with his laptop",
        # "on a table", including leading preposition + article + adjectives
        patterns = [
            # "<prep> a/an/the [adj ...] <noun>"  (e.g. "on his laptop", "with a red table")
            rf"\s+(?:on|in|at|with|by|near|beside|under|behind|holding)\s+(?:a|an|the|his|her|its)?\s*(?:\w+\s+){{0,2}}{re.escape(noun)}\b",
            # "a/an/the [adj ...] <noun>"
            rf"\s+(?:a|an|the|his|her|its)\s+(?:\w+\s+){{0,2}}{re.escape(noun)}\b",
            # bare "<noun>"
            rf"\s*\b{re.escape(noun)}\b",
        ]
        for pat in patterns:
            cleaned = re.sub(pat, "", cleaned, flags=re.IGNORECASE)

    # Remove dangling prepositions at the end ("A man is sitting at .")
    cleaned = re.sub(r"\s+(?:on|in|at|with|by|near|beside|holding|is|and|of|for|from)\s*\.?\s*$",
                     ".", cleaned, flags=re.IGNORECASE)

    # Collapse "sitting at with" -> "sitting with", "holding a ." -> "."
    cleaned = re.sub(r"\s+(?:at|in|on)\s+(with|and|by)\b", r" \1", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+(?:a|an|the)\s*\.", ".", cleaned, flags=re.IGNORECASE)

    # Tidy whitespace and punctuation
    cleaned = re.sub(r",\s*,", ",", cleaned)          # double commas
    cleaned = re.sub(r",\s*(and|or)\b", r" \1", cleaned, flags=re.IGNORECASE)  # ", and" -> " and"
    cleaned = re.sub(r"\s+,", ",", cleaned)
    cleaned = re.sub(r"\s+\.", ".", cleaned)
    cleaned = re.sub(r"\.{2,}", ".", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()

    # Sanity check — if cleanup destroyed the sentence, return a safe fallback
    if not cleaned or len(cleaned.split()) < 3:
        return "The image content could not be fully verified."

    if not cleaned.endswith("."):
        cleaned += "."
    return cleaned


# -- Step 6: Visualization ------------------------------------------------------

def save_result_figure(
    image: Image.Image,
    detection: dict,
    original_caption: str,
    corrected_caption: str,
    hallucinated_nouns: list[str],
    confirmed_nouns: list[str],
    non_detectable_nouns: list[str],
    image_id: str,
    output_dir: Path = OUTPUT_DIR,
    gt_captions: list[str] | None = None,
):
    """
    Save a report-ready figure with:
      - Top: original image with YOLO boxes (left) and GT caption box (right)
      - Bottom: a structured caption-comparison panel that scales to content

    Layout uses gridspec so sections never overlap regardless of caption length.
    """
    import textwrap
    from matplotlib.gridspec import GridSpec

    WRAP_WIDTH = 75

    def _wrap(text: str | None) -> list[str]:
        if not text:
            return ["—"]
        return textwrap.wrap(text.strip(), width=WRAP_WIDTH) or ["—"]

    # Build sections (label, text, label_color, text_color, italic)
    sections: list[tuple[str, str, str, str, bool]] = [
        ("Original Caption (VLM)",      original_caption,                    "#333333", "#222222", True),
    ]
    if gt_captions:
        sections.append(
            ("Ground Truth Caption (COCO)", gt_captions[0],                  "#16A085", "#0E6655", True)
        )
    sections.extend([
        ("Hallucinated Objects",
            ", ".join(hallucinated_nouns) if hallucinated_nouns else "None [OK]",
            "#C0392B",
            "#C0392B" if hallucinated_nouns else "#27AE60",
            False),
        ("Confirmed Objects",
            ", ".join(confirmed_nouns) if confirmed_nouns else "—",
            "#27AE60", "#27AE60", False),
        ("Not Verifiable (scene/location)",
            ", ".join(non_detectable_nouns) if non_detectable_nouns else "—",
            "#7F8C8D", "#7F8C8D", False),
        ("Corrected Caption (DGCV)",     corrected_caption,                  "#2980B9", "#1A252F", True),
    ])

    # Compute total text-area lines needed
    total_text_lines = 0
    wrapped_sections = []
    for label, text, lc, tc, it in sections:
        wrapped = _wrap(text)
        wrapped_sections.append((label, wrapped, lc, tc, it))
        total_text_lines += 1 + len(wrapped) + 1  # label + body + spacer

    # Image panel height in inches; text panel scales linearly with line count
    img_h_in   = 7.0
    line_h_in  = 0.28
    text_h_in  = max(6.0, total_text_lines * line_h_in)
    fig_h      = max(img_h_in, text_h_in) + 1.0
    fig_w      = 18

    fig = plt.figure(figsize=(fig_w, fig_h))
    fig.patch.set_facecolor("#F8F8F8")
    gs = GridSpec(1, 2, width_ratios=[1.1, 1.0], wspace=0.05,
                  left=0.02, right=0.98, top=0.97, bottom=0.03)

    # -- Left: YOLO detections on image --
    ax_img = fig.add_subplot(gs[0, 0])
    ax_img.imshow(image)
    ax_img.set_title("YOLOv10 Detections", fontsize=13, fontweight="bold", pad=10)
    ax_img.axis("off")

    palette = plt.cm.Set2.colors
    label_color_map: dict[str, tuple] = {}
    for i, (label, box, score) in enumerate(zip(
        detection["labels"], detection["boxes"], detection["scores"]
    )):
        x1, y1, x2, y2 = box
        if label not in label_color_map:
            label_color_map[label] = palette[len(label_color_map) % len(palette)]
        color = label_color_map[label]
        ax_img.add_patch(mpatches.FancyBboxPatch(
            (x1, y1), x2 - x1, y2 - y1,
            boxstyle="round,pad=2", linewidth=2,
            edgecolor=color, facecolor="none",
        ))
        ax_img.text(
            x1 + 3, y1 - 6, f"{label} {score:.2f}",
            fontsize=8, color="white",
            bbox=dict(facecolor=color, alpha=0.85, pad=1, edgecolor="none"),
        )

    # -- Right: caption comparison panel --
    ax_txt = fig.add_subplot(gs[0, 1])
    ax_txt.set_facecolor("#F8F8F8")
    ax_txt.axis("off")
    ax_txt.set_title("Caption Comparison", fontsize=13, fontweight="bold", pad=10)

    # Each line takes 1/total_text_lines of the axes height — guarantees no overlap.
    line_step = 1.0 / max(total_text_lines, 1)

    y = 0.985
    for label, wrapped, lc, tc, italic in wrapped_sections:
        # Section label
        ax_txt.text(0.02, y, label + ":", fontsize=10, fontweight="bold",
                    color=lc, transform=ax_txt.transAxes,
                    verticalalignment="top")
        y -= line_step

        # Section body — write each wrapped line on its own discrete y position
        for line in wrapped:
            ax_txt.text(0.02, y, line, fontsize=9.5,
                        color=tc, transform=ax_txt.transAxes,
                        verticalalignment="top",
                        style="italic" if italic else "normal")
            y -= line_step

        # Spacer between sections
        y -= line_step

    out_path = output_dir / f"{image_id}_result.png"
    plt.savefig(out_path, dpi=140, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"    [+] Figure saved: {out_path}")
    return str(out_path)


# -- Main Runner ----------------------------------------------------------------

def run_pipeline(image: Image.Image, image_id: str, models: dict,
                 gt_captions: list[str] | None = None) -> dict:
    """Run the full DGCV pipeline on a single image."""
    print(f"\n{'='*60}")
    print(f"  Processing: {image_id}")
    print(f"{'='*60}")

    llava_model = models["vlm_model"]
    llava_proc  = models["vlm_processor"]
    yolo_model  = models["yolo"]
    nlp         = models["nlp"]
    model_name  = models["model_name"]

    # Step 1: Generate caption
    print(f"  [1] Generating caption with {model_name.upper()}...")
    t0 = time.perf_counter()
    caption = generate_caption(image, llava_model, llava_proc, model_name,
                               max_tokens=models.get("max_caption_tokens", 100))
    t_caption = time.perf_counter() - t0
    print(f"      Caption: {caption}")
    print(f"      Time: {t_caption:.2f}s")

    # Step 2: Extract nouns
    print("  [2] Extracting object nouns...")
    t0 = time.perf_counter()
    nouns = extract_object_nouns(caption, nlp)
    t_noun = time.perf_counter() - t0
    print(f"      Nouns:   {nouns}")

    # Step 3: Detect objects
    detector = models.get("detector", "yolo")
    print(f"  [3] Running detection ({detector})...")
    t0 = time.perf_counter()
    detection = detect_objects(image, models, conf=models.get("conf", YOLO_CONFIDENCE_THRESHOLD))
    t_detect = time.perf_counter() - t0
    print(f"      Detected: {list(set(detection['labels']))}")
    print(f"      Time: {t_detect:.2f}s")

    # Step 4: Cross-validate
    print("  [4] Cross-validating...")
    t0 = time.perf_counter()
    validation = cross_validate(nouns, detection["labels"])
    t_validate = time.perf_counter() - t0
    if validation["match_details"]:
        matches_str = ", ".join(f"{n} ({mt})" for n, mt in validation["match_details"].items())
        print(f"      Confirmed:      {matches_str}")
    else:
        print(f"      Confirmed:      {validation['confirmed']}")
    print(f"      Non-detectable: {validation['non_detectable']}")
    print(f"      Hallucinated:   {validation['hallucinated']}")

    # Step 5: Correct caption
    t_correct = 0.0
    if validation["hallucinated"]:
        print("  [5] Correcting caption via re-prompting...")
        t0 = time.perf_counter()
        correction = correct_caption(
            image, caption, validation["hallucinated"],
            model=models["vlm_model"],
            processor=models["vlm_processor"],
            model_name=models.get("model_name", "llava"),
        )
        corrected = correction["caption"]
        t_correct = time.perf_counter() - t0
        print(f"      Corrected: {corrected}")
        print(f"      Time: {t_correct:.2f}s")
    else:
        corrected = caption
        correction = {"outcome": "no_correction", "attempts": 0, "strip_used": False}
        print("  [5] No hallucinations found — caption unchanged.")

    t_total = t_caption + t_noun + t_detect + t_validate + t_correct
    latency = {
        "caption_s":    round(t_caption,  3),
        "detection_s":  round(t_detect,   3),
        "noun_s":       round(t_noun,     4),
        "validation_s": round(t_validate, 4),
        "correction_s": round(t_correct,  3),
        "total_s":      round(t_total,    3),
    }
    print(f"  ⏱  Total pipeline time: {t_total:.2f}s")

    # Step 6: Save figure (optional)
    fig_path = None
    if models.get("save_figures", True):
        print("  [6] Saving figure...")
        base_dir = models.get("figures_dir", OUTPUT_DIR)
        # Split into subfolders based on whether hallucinations were found
        if validation["hallucinated"]:
            fig_subdir = base_dir / "hallucinated"
        else:
            fig_subdir = base_dir / "clean"
        fig_subdir.mkdir(parents=True, exist_ok=True)
        fig_path = save_result_figure(
            image, detection, caption, corrected,
            validation["hallucinated"], validation["confirmed"],
            validation["non_detectable"], image_id,
            output_dir=fig_subdir,
            gt_captions=gt_captions,
        )
    else:
        print("  [6] Figure saving skipped (--no-figures).")

    result = {
        "image_id":              image_id,
        "original_caption":      caption,
        "extracted_nouns":       nouns,
        "detected_objects":      list(set(detection["labels"])),
        "confirmed_nouns":       validation["confirmed"],
        "non_detectable_nouns":  validation["non_detectable"],
        "hallucinated_nouns":    validation["hallucinated"],
        "match_details":         validation["match_details"],
        "corrected_caption":     corrected,
        "correction_outcome":    correction["outcome"],
        "correction_attempts":   correction["attempts"],
        "strip_used":            correction["strip_used"],
        "figure_path":           fig_path,
        "latency":               latency,
    }

    return result


def main():
    global COCO_DIR, COCO_IMAGES_DIR, COCO_ANN_FILE, OUTPUT_DIR, YOLO_CONFIDENCE_THRESHOLD
    parser = argparse.ArgumentParser(
        description="DGCV Pipeline — runs Detector-Guided Caption Verification on COCO val2017.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # -- VLM --
    parser.add_argument("--model", choices=["llava", "instructblip"], default="llava",
                        help="Vision-Language Model to use for captioning")
    parser.add_argument("--max-caption-tokens", type=int, default=100,
                        help="Maximum tokens for the generated caption")

    # -- Detector --
    parser.add_argument("--detector", choices=["yolo", "rtdetr", "ensemble"],
                        default="yolo",
                        help="Object detector to use (ensemble = YOLOv10 + RT-DETR)")
    parser.add_argument("--yolo-model", default=YOLO_MODEL_ID,
                        help="YOLO model weights file (e.g. yolov10n.pt, yolov10m.pt)")
    parser.add_argument("--conf", type=float, default=YOLO_CONFIDENCE_THRESHOLD,
                        help="Detector confidence threshold")

    # -- Dataset --
    parser.add_argument("--coco-dir", type=Path, default=COCO_DIR,
                        help="Root path of COCO 2017 dataset")
    parser.add_argument("--samples", type=int, default=NUM_SAMPLES,
                        help="Number of COCO val2017 images to sample")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED,
                        help="Random seed for sampling reproducibility")

    # -- Output --
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR,
                        help="Directory to save figures and results JSON")
    parser.add_argument("--results-name", default=None,
                        help="Custom filename for results JSON "
                             "(default: results_<model>.json)")
    parser.add_argument("--no-figures", action="store_true",
                        help="Skip per-image figure generation (faster)")

    args = parser.parse_args()

    # Apply args to global config
    
    COCO_DIR        = args.coco_dir
    COCO_IMAGES_DIR = COCO_DIR  / "val2017"
    if not COCO_IMAGES_DIR.exists():
        # Some dataset layouts put val2017 directly under coco_dir
        alt = COCO_DIR / "val2017"
        if alt.exists():
            COCO_IMAGES_DIR = alt
    COCO_ANN_FILE   = COCO_DIR / "annotations" / "instances_val2017.json"
    OUTPUT_DIR      = args.output_dir
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    YOLO_CONFIDENCE_THRESHOLD = args.conf

    if not COCO_IMAGES_DIR.exists():
        raise FileNotFoundError(f"COCO images not found at: {COCO_IMAGES_DIR}")
    if not COCO_ANN_FILE.exists():
        raise FileNotFoundError(f"COCO annotations not found at: {COCO_ANN_FILE}")

    print(f"[*] VLM             : {args.model.upper()}")
    print(f"[*] Detector        : {args.detector.upper()}")
    print(f"[*] YOLO model      : {args.yolo_model}")
    print(f"[*] Conf threshold  : {args.conf}")
    print(f"[*] Samples         : {args.samples}")
    print(f"[*] COCO dir        : {COCO_DIR}")
    print(f"[*] Output dir      : {OUTPUT_DIR}\n")

    # Load VLM
    vlm_model, vlm_processor = load_vlm(args.model)

    # Load detectors
    yolo_model = load_yolo(args.yolo_model)
    rtdetr_model = rtdetr_proc = None
    if args.detector in ("rtdetr", "ensemble"):
        rtdetr_model, rtdetr_proc = load_rtdetr()

    nlp = load_spacy()

    # Figures go into outputs/<model>/<detector>/ subfolder
    figures_dir = OUTPUT_DIR / args.model / args.detector
    figures_dir.mkdir(parents=True, exist_ok=True)

    models = {
        "vlm_model":           vlm_model,
        "vlm_processor":       vlm_processor,
        "yolo":                yolo_model,
        "rtdetr_model":        rtdetr_model,
        "rtdetr_proc":         rtdetr_proc,
        "nlp":                 nlp,
        "model_name":          args.model,
        "detector":            args.detector,
        "conf":                args.conf,
        "max_caption_tokens":  args.max_caption_tokens,
        "save_figures":        not args.no_figures,
        "figures_dir":         figures_dir,
    }

    # Sample images
    samples = sample_coco_images(num_samples=args.samples, seed=args.seed)

    all_results = []
    for sample in samples:
        try:
            image = load_image_from_path(sample["path"])
        except Exception as e:
            print(f"    [!] Could not load {sample['path']}: {e}")
            continue

        result = run_pipeline(
            image, sample["id"], models,
            gt_captions=sample.get("gt_captions"),
        )
        result["coco_file"]  = sample["file_name"]
        result["vlm_model"]  = args.model
        result["gt_captions"] = sample.get("gt_captions", [])
        all_results.append(result)

    # Save JSON
    results_filename = args.results_name or f"results_{args.model}_{args.detector}.json"
    json_path = OUTPUT_DIR / results_filename
    with open(json_path, "w") as f:
        json.dump(all_results, f, indent=2)

    # Summary
    print(f"\n{'='*60}")
    print(f"  SUMMARY ({len(all_results)} images)")
    print(f"  VLM: {args.model.upper()}  |  Detector: {args.detector.upper()}")
    print(f"{'='*60}")
    total_hallucinated   = sum(len(r["hallucinated_nouns"])   for r in all_results)
    total_confirmed      = sum(len(r["confirmed_nouns"])       for r in all_results)
    total_non_detectable = sum(len(r["non_detectable_nouns"])  for r in all_results)
    total_nouns          = total_hallucinated + total_confirmed + total_non_detectable
    total_detectable     = total_hallucinated + total_confirmed

    overall_rate    = (total_hallucinated / total_nouns      * 100) if total_nouns      > 0 else 0
    detectable_rate = (total_hallucinated / total_detectable * 100) if total_detectable > 0 else 0

    print(f"  Total nouns extracted           : {total_nouns}")
    print(f"    - Detectable (YOLO classes)   : {total_detectable}")
    print(f"    - Non-detectable (scene/loc.) : {total_non_detectable}")
    print(f"  Total hallucinations            : {total_hallucinated}")
    print(f"")
    print(f"  Hallucination rate (all nouns)        : {overall_rate:.1f}%")
    print(f"  Hallucination rate (detectable only)  : {detectable_rate:.1f}%  <-- primary metric")

    # Latency summary
    if all_results and "latency" in all_results[0]:
        lats = [r["latency"] for r in all_results]
        avg_total   = sum(l["total_s"]      for l in lats) / len(lats)
        avg_caption = sum(l["caption_s"]    for l in lats) / len(lats)
        avg_detect  = sum(l["detection_s"]  for l in lats) / len(lats)
        avg_correct = sum(l["correction_s"] for l in lats) / len(lats)
        print(f"\n  -- Average Latency per Image --")
        print(f"  Caption generation : {avg_caption:.2f}s")
        print(f"  Object detection   : {avg_detect:.2f}s")
        print(f"  Caption correction : {avg_correct:.2f}s")
        print(f"  Total pipeline     : {avg_total:.2f}s")

    print(f"\n  Results JSON : {json_path}")
    print(f"  Figures      : {figures_dir}/hallucinated  and  {figures_dir}/clean")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()