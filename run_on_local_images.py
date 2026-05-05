"""
run_on_local_images.py
----------------------
Use this if you want to run the DGCV pipeline on your own images
instead of the default COCO sample URLs.

Usage:
    python run_on_local_images.py --images path/to/img1.jpg path/to/img2.jpg
"""

import argparse
from pathlib import Path
from pipeline import load_llava, load_yolo, load_spacy, load_image_from_path, run_pipeline
import json

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)


def main():
    parser = argparse.ArgumentParser(description="Run DGCV on local images.")
    parser.add_argument("--images", nargs="+", required=True, help="Paths to image files.")
    args = parser.parse_args()

    llava_model, llava_processor = load_llava()
    yolo_model = load_yolo()
    nlp = load_spacy()

    models = {
        "llava_model":     llava_model,
        "llava_processor": llava_processor,
        "yolo":            yolo_model,
        "nlp":             nlp,
    }

    all_results = []
    for img_path in args.images:
        img_path = Path(img_path)
        if not img_path.exists():
            print(f"[!] File not found: {img_path}")
            continue
        image = load_image_from_path(str(img_path))
        result = run_pipeline(image, img_path.stem, models)
        all_results.append(result)

    json_path = OUTPUT_DIR / "results_local.json"
    with open(json_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n[+] Done. Results saved to {json_path}")


if __name__ == "__main__":
    main()
