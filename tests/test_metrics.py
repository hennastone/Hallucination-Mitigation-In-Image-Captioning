"""Unit tests for the COCO object matching behind CHAIR (python -m pytest tests/)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import metrics as M  # noqa: E402


def test_vocabulary_has_80_classes():
    assert len(M.COCO_CLASSES) == 80
    assert len(set(M.COCO_CLASSES)) == 80


def test_all_classes_are_recognised():
    for cls in M.COCO_CLASSES:
        assert M.coco_mentions(f"There is a {cls} here.") == {cls}, cls


def test_synonyms_and_plurals():
    assert M.coco_mentions("People riding bikes past buses and cars.") == {
        "person", "bicycle", "bus", "car"}
    assert M.coco_mentions("Several elephants, giraffes and benches.") == {
        "elephant", "giraffe", "bench"}
    assert M.coco_mentions("A cellphone, a fridge and two doughnuts.") == {
        "cell phone", "refrigerator", "donut"}


def test_two_word_names_are_not_double_counted():
    assert M.coco_mentions("Two hot dogs and a dog.") == {"hot dog", "dog"}
    assert M.coco_mentions("A teddy bear next to a brown bear.") == {"teddy bear", "bear"}


def test_context_rules():
    assert M.coco_mentions("Orange traffic cones near a stop sign.") == {"stop sign"}
    assert M.coco_mentions("A bowl of oranges and an orange.") == {"bowl", "orange"}
    assert M.coco_mentions("A man wearing glasses and a green tie.") == {"person", "tie"}
    assert M.coco_mentions("Two wine glasses and a glass of water.") == {"wine glass"}
    assert M.coco_mentions("He holds a magnifying glass.") == set()


def test_canonicalize_detector_and_parser_labels():
    assert M.canonicalize("tennis racket") == "tennis racket"
    assert M.canonicalize("Racket") == "tennis racket"
    assert M.canonicalize("red car") == "car"
    assert M.canonicalize("sky") is None


def test_chair_on_toy_example():
    results = [
        {"image_id": "coco_000000000001", "cap": "A dog and a cat on a couch."},
        {"image_id": "coco_000000000002", "cap": "A person riding a horse."},
    ]
    gt = {1: {"dog", "couch"}, 2: {"person", "horse"}}
    c = M.chair(results, gt, "cap")
    assert c["mentioned"] == 5 and c["hallucinated"] == 1      # the cat
    assert abs(c["CHAIR_i"] - 1 / 5) < 1e-9
    assert abs(c["CHAIR_s"] - 1 / 2) < 1e-9


def test_orange_fruit_vs_colour():
    assert M.coco_mentions("An orange on the plate.") == {"orange"}
    assert M.coco_mentions("An orange and white cat.") == {"cat"}
    assert M.coco_mentions("A man in an orange shirt.") == {"person"}
