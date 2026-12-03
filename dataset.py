"""COCO image-level classification dataset with geometry-safe OpenCV transforms."""
from __future__ import annotations
import json, random
from pathlib import Path
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

def load_coco(annotation_file: str | Path):
    data = json.loads(Path(annotation_file).read_text(encoding="utf-8"))
    images = {item["id"]: item for item in data["images"]}
    categories = sorted(data["categories"], key=lambda x: x["id"])
    cat_to_idx = {cat["id"]: i for i, cat in enumerate(categories)}
    anns_by_image = {image_id: [] for image_id in images}
    for ann in data["annotations"]:
        if ann["image_id"] in anns_by_image:
            anns_by_image[ann["image_id"]].append(ann)
    return data, images, categories, cat_to_idx, anns_by_image

def transform_image_and_boxes(image, boxes, size=224, augment=False):
    """Resize/flip image and update xywh boxes using identical geometry."""
    h, w = image.shape[:2]
    scale = size / max(h, w)
    new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    pad_x, pad_y = (size - new_w) // 2, (size - new_h) // 2
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    canvas[pad_y:pad_y+new_h, pad_x:pad_x+new_w] = image
    out_boxes = []
    for x, y, bw, bh in boxes:
        out_boxes.append([x*scale+pad_x, y*scale+pad_y, bw*scale, bh*scale])
    if augment and random.random() < 0.5:
        canvas = cv2.flip(canvas, 1)
        out_boxes = [[size-(x+bw), y, bw, bh] for x,y,bw,bh in out_boxes]
    if augment and random.random() < 0.35:
        angle = random.uniform(-8, 8)
        matrix = cv2.getRotationMatrix2D((size/2, size/2), angle, 1.0)
        canvas = cv2.warpAffine(canvas, matrix, (size, size), borderMode=cv2.BORDER_CONSTANT)
        rotated = []
        for x,y,bw,bh in out_boxes:
            corners = np.array([[x,y,1],[x+bw,y,1],[x,y+bh,1],[x+bw,y+bh,1]], dtype=np.float32)
            transformed = corners @ matrix.T
            x1,y1 = transformed.min(axis=0); x2,y2 = transformed.max(axis=0)
            x1,y1=max(0,x1),max(0,y1); x2,y2=min(size,x2),min(size,y2)
            if x2>x1 and y2>y1: rotated.append([x1,y1,x2-x1,y2-y1])
        out_boxes = rotated
    canvas = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    mean = np.array([0.485,0.456,0.406], dtype=np.float32)
    std = np.array([0.229,0.224,0.225], dtype=np.float32)
    canvas = (canvas-mean)/std
    return torch.from_numpy(canvas.transpose(2,0,1).copy()), out_boxes

class CocoClassificationDataset(Dataset):
    """Multi-label image classification view of COCO detection annotations."""
    def __init__(self, annotation_file, image_dir, image_ids=None, image_size=224, augment=False):
        self.data, self.images, self.categories, self.cat_to_idx, self.anns = load_coco(annotation_file)
        self.image_dir, self.image_size, self.augment = Path(image_dir), image_size, augment
        self.ids = list(image_ids) if image_ids is not None else list(self.images)
        self.num_classes = len(self.categories)
    def __len__(self): return len(self.ids)
    def __getitem__(self, index):
        image_id = self.ids[index]
        record = self.images[image_id]
        path = self.image_dir / record["file_name"]
        image = cv2.imread(str(path))
        if image is None: raise FileNotFoundError(f"Cannot read image: {path}")
        anns = self.anns.get(image_id, [])
        boxes = [a["bbox"] for a in anns]
        tensor, _ = transform_image_and_boxes(image, boxes, self.image_size, self.augment)
        target = np.zeros(self.num_classes, dtype=np.float32)
        for ann in anns:
            if ann["category_id"] in self.cat_to_idx:
                target[self.cat_to_idx[ann["category_id"]]] = 1.0
        return tensor, torch.from_numpy(target)
