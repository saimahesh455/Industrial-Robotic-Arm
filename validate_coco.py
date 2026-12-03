import argparse, json
from pathlib import Path

def validate(annotation, image_dir):
    data=json.loads(Path(annotation).read_text(encoding="utf-8"))
    required={"images","annotations","categories"}
    missing=required-set(data)
    errors=[]
    if missing: errors.append(f"Missing top-level keys: {sorted(missing)}")
    image_ids={x["id"] for x in data.get("images",[])}
    category_ids={x["id"] for x in data.get("categories",[])}
    for im in data.get("images",[]):
        path=Path(image_dir)/im["file_name"]
        if not path.exists(): errors.append(f"Missing image file: {path}")
        if im.get("width",0)<=0 or im.get("height",0)<=0: errors.append(f"Invalid dimensions: {im}")
    for ann in data.get("annotations",[]):
        if ann.get("image_id") not in image_ids: errors.append(f"Unknown image_id in annotation {ann.get('id')}")
        if ann.get("category_id") not in category_ids: errors.append(f"Unknown category_id in annotation {ann.get('id')}")
        box=ann.get("bbox",[])
        if len(box)!=4 or box[2]<=0 or box[3]<=0: errors.append(f"Invalid bbox in annotation {ann.get('id')}")
    print(f"Images: {len(data.get('images',[]))}; annotations: {len(data.get('annotations',[]))}; categories: {len(data.get('categories',[]))}")
    if errors:
        print("\n".join(errors[:50])); raise SystemExit(1)
    print("COCO structural validation passed.")

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--annotation",required=True); p.add_argument("--image-dir",required=True)
    a=p.parse_args(); validate(a.annotation,a.image_dir)
