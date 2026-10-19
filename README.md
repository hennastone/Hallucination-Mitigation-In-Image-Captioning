# Detector-Guided Caption Verification (DGCV)

**A training-free fix for object hallucination in vision-language model captions.** An object detector fact-checks the objects a VLM mentions; anything the detector cannot confirm is sent back to the VLM to be rewritten.

![DGCV example](assets/example_suitcase.jpg)

*LLaVA-1.5 says the suitcase is "placed on a table". YOLOv10 finds only the suitcase, so "table" is flagged and the caption is regenerated without it. "The suitcase is open" survives: object detection cannot check attributes or states (see [Limitations](#limitations)).*

## How it works

1. **Caption.** LLaVA-1.5-7B or InstructBLIP-Vicuna-7B (4-bit NF4), greedy decoding, up to 100 new tokens, prompted for a detailed description.
2. **Extract objects.** spaCy (`en_core_web_sm`) pulls out the nouns, singularised, with meta-words like "image" or "scene" removed.
3. **Detect.** YOLOv10m on the same image (confidence ≥ 0.20). RT-DETR-r50 and a union ensemble are available as alternatives.
4. **Cross-check.** Every noun that belongs to the 80 COCO classes is matched against the detections: exact name, then multi-word name, then a synonym map, then WordNet similarity (≥ 0.5). Nouns outside COCO, such as "sky" or "street", are left alone.
5. **Correct.** The VLM is re-prompted to describe the image without the unconfirmed words, for up to 3 attempts. If a flagged word still appears, it is stripped deterministically.

The VLM is never fine-tuned. It is treated as a black box, so the same verifier works with any captioning model.

## Results

500 random MS-COCO val2017 images (seed 42), the same images for both models. Lower is better for CHAIR, higher is better for METEOR and BLEU-4.

| Metric | LLaVA-1.5-7B before | after | InstructBLIP-7B before | after |
|---|---:|---:|---:|---:|
| CHAIR-i (%) | 24.6 | **14.7** | 24.7 | **11.4** |
| CHAIR-s (%) | 45.3 | **25.1** | 43.1 | **19.8** |
| METEOR | 0.203 | 0.203 | 0.208 | 0.214 |
| BLEU-4 | 0.060 | 0.062 | 0.062 | 0.068 |

- **Hallucinated object mentions drop by 40% (LLaVA) and 54% (InstructBLIP)**, with no loss in METEOR or BLEU-4.
- **Flag quality vs COCO ground truth:** 75.9% / 77.2% of flagged words are real hallucinations (precision), and 83.8% / 83.2% of real hallucinations get flagged (recall).
- **The detector is the bottleneck:** YOLOv10m finds 81.2% of the annotated object classes per image, and a real object it misses gets flagged as a hallucination.
- **Re-prompting vs stripping:** about half of the captions need no correction. Of those that do, re-prompting alone succeeds for 34.7% (LLaVA) and 46.0% (InstructBLIP); the rest use the strip fallback.
- **Cost:** 5.8 s (LLaVA) and 7.1 s (InstructBLIP) per image end to end. Detection adds 11–14 ms; re-prompting adds about 3 s on average.
- **Stability:** over six random 100-image subsets, CHAIR-i after correction is 13.3 ± 2.1% (LLaVA) and 10.6 ± 1.2% (InstructBLIP).

Full reports are in [`outputs/gt_report_llava.json`](outputs/gt_report_llava.json), [`outputs/gt_report_instructblip.json`](outputs/gt_report_instructblip.json) and [`outputs/model_comparison.json`](outputs/model_comparison.json). Every caption before and after correction, with its flagged words and timings, is in `outputs/results_*_yolo.json`.

### How the metrics are computed

- **CHAIR** ([Rohrbach et al., 2018](https://arxiv.org/abs/1809.02156)) is computed over all 80 COCO classes against the instance annotations. CHAIR-i is hallucinated mentions over all object mentions; CHAIR-s is the share of captions with at least one hallucination. [`metrics.py`](metrics.py) handles synonyms, plurals and two-word class names, with a few context rules: "hot dog" is not a dog, "wearing glasses" is not a wine glass, and "an orange shirt" is a colour. The rules are covered by [`tests/test_metrics.py`](tests/test_metrics.py).
- **BLEU-4 and METEOR** come from the official COCO caption toolkit ([`pycocoevalcap`](https://github.com/salaniz/pycocoevalcap)).
- **CIDEr-D** is written to the JSON reports but not used. Its length penalty drives it to about zero when 60–70-word captions are scored against 10-word COCO references.
- An earlier version of this evaluation matched only a 21-class subset of COCO and under-counted hallucinations (reported as CHAIR-i 21.8 → 10.1 and 24.1 → 8.5). All numbers above use the full 80-class vocabulary, and every analysis script now imports the same implementation.

## Ablations

Confidence threshold sweep (τ = 0.10–0.50) and detector comparison (YOLOv10m, RT-DETR-r50, union ensemble) on the same 500 images. Plots and numbers are in `outputs/ablation_*`.

- CHAIR-i after correction stays within 1.3 pp across all six thresholds for both models.
- The detector choice changes CHAIR-i by less than 1 pp. The ensemble is marginally best for LLaVA and YOLOv10m alone for InstructBLIP.
- Two runs of the identical setting (LLaVA, YOLOv10m, τ = 0.20) differ by 0.9 pp, which is as large as most differences in these tables. The ablation therefore shows that DGCV is **insensitive** to τ and detector choice; it does not rank them.

These files were produced before the metric fix above (21-class CHAIR and a CIDEr variant without length penalty), so compare rows within a table, not against the main results. `RUN_ABLATIONS=1 ./run_all.sh` regenerates them with the current metrics.

## Limitations

- **A detector miss deletes a real object.** If YOLO misses something that is really there, DGCV removes it from a correct caption. In `coco_000000301061`, an elephant inside a trailer is flagged and stripped.
- **The strip fallback can break sentences.** It is used for 65% (LLaVA) and 54% (InstructBLIP) of the corrected captions and can leave fragments such as "A man is standing next to that is inside a trailer."
- **Rewritten captions are not re-verified.** The VLM can add new objects while rewriting: 26 of 90 (LLaVA) and 22 of 115 (InstructBLIP) successful rewrites mention an object that is not in the image. In `coco_000000323151`, InstructBLIP drops the phone and bottle but adds a glass of beer, a fork, a knife and a spoon.
- **Only object presence is checked.** Attributes, counts, states and relations ("the suitcase is open") pass through unverified, and only the 80 COCO classes can be checked at all.
- **Captions are long** (median 66 words), so CHAIR here is not directly comparable to results reported for 64-token or 512-token generation settings.

## Reproducing

Requirements: Python 3.10+, a CUDA GPU with about 12 GB for the 4-bit VLMs (needed only for captioning), and Java 8+ for METEOR.

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

Put COCO 2017 validation data in `coco2017/`: images in `coco2017/val2017/` and annotations in `coco2017/annotations/` (`instances_val2017.json`, plus `captions_val2017.json` for the reference captions).

```bash
./run_all.sh                     # caption + correct 500 images, then all evaluation (GPU)
SKIP_PIPELINE=1 ./run_all.sh     # re-evaluate the included results; CPU only, needs instances_val2017.json
RUN_ABLATIONS=1 ./run_all.sh     # also run the ablations (slow)
python run_on_local_images.py --images my_photo.jpg   # try it on your own images
python -m pytest tests/
```

`SKIP_PIPELINE=1 ./run_all.sh` reproduces every number in the `outputs/` JSON reports exactly (ablations excepted); plots can differ slightly in fonts.

## Repository layout

| File | Purpose |
|---|---|
| `pipeline.py` | The DGCV pipeline: captioning, noun extraction, detection, cross-checking, correction |
| `metrics.py` | CHAIR, COCO vocabulary matching and caption metrics, shared by all analysis scripts |
| `evaluate_with_gt.py` | Main results against COCO ground truth |
| `compare_models.py` | LLaVA vs InstructBLIP side by side |
| `ablation.py`, `run_ablations.sh` | Threshold sweep and detector comparison |
| `analyze_seed_robustness.py` | Stability across random image subsets |
| `failure_analysis.py`, `pipeline_diagnostics.py` | Where wrong flags come from, and how nouns were matched |
| `analyze_caption_quality.py`, `latency_distribution.py`, `analyze_sample_distribution.py` | Caption length and wording, timing, and sample composition |
| `evaluate.py` | Quick summaries of a results file without ground truth |
| `run_on_local_images.py` | Run DGCV on your own images |
| `run_all.sh` | One command for every number in this README |

## References

- Rohrbach et al., "Object Hallucination in Image Captioning", EMNLP 2018. [arXiv:1809.02156](https://arxiv.org/abs/1809.02156)
- Liu et al., "Improved Baselines with Visual Instruction Tuning" (LLaVA-1.5), CVPR 2024. [arXiv:2310.03744](https://arxiv.org/abs/2310.03744)
- Dai et al., "InstructBLIP: Towards General-purpose Vision-Language Models with Instruction Tuning", NeurIPS 2023. [arXiv:2305.06500](https://arxiv.org/abs/2305.06500)
- Wang et al., "YOLOv10: Real-Time End-to-End Object Detection", NeurIPS 2024. [arXiv:2405.14458](https://arxiv.org/abs/2405.14458)
- Zhao et al., "DETRs Beat YOLOs on Real-time Object Detection" (RT-DETR), CVPR 2024. [arXiv:2304.08069](https://arxiv.org/abs/2304.08069)
- Lin et al., "Microsoft COCO: Common Objects in Context", ECCV 2014. [arXiv:1405.0312](https://arxiv.org/abs/1405.0312)

---

Computer vision course project, Istanbul Technical University, 2026 · Ahmet Furkan Kınataş
