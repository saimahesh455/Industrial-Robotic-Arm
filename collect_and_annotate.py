"""Playwright image discovery/download and Grounding DINO COCO annotation."""
from __future__ import annotations
import argparse, json, time, hashlib
from pathlib import Path
from urllib.parse import quote
from io import BytesIO

import numpy as np
import requests
from PIL import Image
from tqdm import tqdm
from playwright.sync_api import sync_playwright
import torch
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; DatasetResearchBot/1.0)"}

def discover_image_urls(query: str, target_count: int, max_pages: int = 8) -> list[str]:
    """Discover image URLs from Bing Images result pages; provider markup may change."""
    found, seen = [], set()
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 1000})
        for page_no in range(max_pages):
            url = f"https://www.bing.com/images/search?q={quote(query)}&first={page_no*35+1}"
            try:
                page.goto(url, wait_until="domcontentloaded", timeout=30000)
                page.wait_for_timeout(1200)
                candidates = page.locator("img").evaluate_all(
                    "(els) => els.map(e => e.getAttribute('src') || e.getAttribute('data-src') || '')"
                )
                for candidate in candidates:
                    if candidate.startswith("http") and candidate not in seen:
                        seen.add(candidate)
                        found.append(candidate)
                        if len(found) >= target_count * 3:
                            break
            except Exception as exc:
                print(f"[WARN] Search page {page_no + 1} failed: {exc}")
            if len(found) >= target_count * 3:
                break
        browser.close()
    return found

def download_images(urls: list[str], image_dir: Path, target_count: int) -> list[Path]:
    image_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    for url in tqdm(urls, desc="Downloading"):
        if len(saved) >= target_count:
            break
        try:
            response = requests.get(url, headers=HEADERS, timeout=15)
            response.raise_for_status()
            image = Image.open(BytesIO(response.content)).convert("RGB")
            if min(image.size) < 128:
                continue
            digest = hashlib.sha256(response.content).hexdigest()[:16]
            path = image_dir / f"{digest}.jpg"
            if not path.exists():
                image.save(path, format="JPEG", quality=92)
            saved.append(path)
        except Exception:
            continue
        time.sleep(0.15)
    return saved

def annotate(paths: list[Path], query: str, annotation_path: Path, model_id: str,
             box_threshold: float, text_threshold: float) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(device).eval()
    images, annotations = [], []
    categories = [{"id": 1, "name": query.strip().lower(), "supercategory": "object"}]
    ann_id = 1
    for image_id, path in enumerate(tqdm(paths, desc="Grounding DINO"), start=1):
        try:
            image = Image.open(path).convert("RGB")
            inputs = processor(images=image, text=[query], return_tensors="pt").to(device)
            with torch.inference_mode():
                outputs = model(**inputs)
            result = processor.post_process_grounded_object_detection(
                outputs, inputs.input_ids, box_threshold=box_threshold,
                text_threshold=text_threshold, target_sizes=[(image.height, image.width)]
            )[0]
            images.append({"id": image_id, "file_name": path.name,
                           "width": image.width, "height": image.height})
            boxes = result.get("boxes", torch.empty((0, 4))).detach().cpu().numpy()
            scores = result.get("scores", torch.empty((0,))).detach().cpu().numpy()
            for box, score in zip(boxes, scores):
                x1, y1, x2, y2 = map(float, box.tolist())
                x1, y1 = max(0.0, x1), max(0.0, y1)
                x2, y2 = min(float(image.width), x2), min(float(image.height), y2)
                width, height = x2 - x1, y2 - y1
                if width <= 1 or height <= 1:
                    continue
                annotations.append({
                    "id": ann_id, "image_id": image_id, "category_id": 1,
                    "bbox": [x1, y1, width, height], "area": width * height,
                    "iscrowd": 0, "score": float(score), "segmentation": []
                })
                ann_id += 1
        except Exception as exc:
            print(f"[WARN] Annotation failed for {path.name}: {exc}")
    dataset = {"info": {"description": "Grounding DINO auto-annotated dataset"},
               "licenses": [], "images": images, "annotations": annotations,
               "categories": categories}
    annotation_path.parent.mkdir(parents=True, exist_ok=True)
    annotation_path.write_text(json.dumps(dataset, indent=2), encoding="utf-8")
    return dataset

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", default="industrial robotic arm")
    parser.add_argument("--target-count", type=int, default=150)
    parser.add_argument("--output-dir", type=Path, default=Path("data"))
    parser.add_argument("--max-pages", type=int, default=8)
    parser.add_argument("--model-id", default="IDEA-Research/grounding-dino-tiny")
    parser.add_argument("--box-threshold", type=float, default=0.30)
    parser.add_argument("--text-threshold", type=float, default=0.25)
    args = parser.parse_args()
    urls = discover_image_urls(args.query, args.target_count, args.max_pages)
    print(f"Discovered {len(urls)} candidate URLs.")
    paths = download_images(urls, args.output_dir / "images", args.target_count)
    print(f"Downloaded {len(paths)} valid images.")
    if not paths:
        raise SystemExit("No images downloaded. Check connectivity/search markup or use an authorized image URL source.")
    data = annotate(paths, args.query, args.output_dir / "annotations" / "instances.json",
                    args.model_id, args.box_threshold, args.text_threshold)
    print(f"COCO saved. images={len(data['images'])}, annotations={len(data['annotations'])}")
    if len(paths) < args.target_count:
        print(f"[WARN] Target was {args.target_count}; only {len(paths)} images were collected.")

if __name__ == "__main__":
    main()
