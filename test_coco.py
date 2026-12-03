import json
from pathlib import Path
from dataset import load_coco, transform_image_and_boxes
import numpy as np

def test_load_coco(tmp_path):
    data={"images":[{"id":1,"file_name":"a.jpg","width":20,"height":10}],
          "categories":[{"id":1,"name":"robot"}],
          "annotations":[{"id":1,"image_id":1,"category_id":1,"bbox":[1,2,5,4]}]}
    p=tmp_path/"coco.json"; p.write_text(json.dumps(data))
    _,images,cats,mapping,anns=load_coco(p)
    assert 1 in images and cats[0]["name"]=="robot"
    assert mapping[1]==0 and len(anns[1])==1

def test_transform_preserves_box_geometry():
    image=np.zeros((100,200,3),dtype=np.uint8)
    tensor,boxes=transform_image_and_boxes(image,[[20,10,40,30]],size=224,augment=False)
    assert tuple(tensor.shape)==(3,224,224)
    assert len(boxes)==1 and boxes[0][2]>0 and boxes[0][3]>0
