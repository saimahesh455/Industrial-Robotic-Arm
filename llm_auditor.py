"""RAG dataset auditor with deterministic Python tools and optional OpenAI tool calling."""
from __future__ import annotations
import argparse, json, math, os
from pathlib import Path
from collections import Counter
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def audit_class_imbalance(coco):
    counts=Counter()
    for ann in coco.get("annotations",[]): counts[ann["category_id"]]+=1
    names={c["id"]:c["name"] for c in coco.get("categories",[])}
    total=sum(counts.values())
    return {"counts":{names.get(k,str(k)):v for k,v in counts.items()},
            "total_annotations":total,
            "imbalance_ratio":(max(counts.values())/max(1,min(counts.values()))) if counts else None}

def audit_small_boxes(coco, area_threshold=1024):
    images={im["id"]:im for im in coco.get("images",[])}
    flagged=[]
    for ann in coco.get("annotations",[]):
        x,y,w,h=ann.get("bbox",[0,0,0,0]); area=max(0,w)*max(0,h)
        if area<area_threshold:
            flagged.append({"annotation_id":ann.get("id"),"image":images.get(ann.get("image_id"),{}).get("file_name"),
                            "category_id":ann.get("category_id"),"area":round(area,2)})
    return {"threshold_pixels":area_threshold,"flagged_count":len(flagged),"examples":flagged[:25]}

def make_documents(coco, metrics_path=None):
    docs=[]
    cats={c["id"]:c["name"] for c in coco.get("categories",[])}
    docs.append("Dataset overview: images=%d annotations=%d categories=%s" %
                (len(coco.get("images",[])),len(coco.get("annotations",[])),cats))
    docs.append("Class annotation counts: "+json.dumps(audit_class_imbalance(coco)))
    docs.append("Small bounding box audit: "+json.dumps(audit_small_boxes(coco)))
    for im in coco.get("images",[]):
        anns=[a for a in coco.get("annotations",[]) if a.get("image_id")==im["id"]]
        docs.append(f"Image {im['file_name']} ({im['width']}x{im['height']}) has {len(anns)} annotations.")
    if metrics_path and Path(metrics_path).exists():
        for line in Path(metrics_path).read_text().splitlines():
            if line.strip(): docs.append("Training metric: "+line)
    return docs

def build_index(docs,index_dir):
    path=Path(index_dir); path.mkdir(parents=True,exist_ok=True)
    (path/"documents.json").write_text(json.dumps(docs,indent=2))
    vectorizer=TfidfVectorizer(stop_words="english")
    matrix=vectorizer.fit_transform(docs)
    import pickle
    with (path/"tfidf.pkl").open("wb") as f: pickle.dump((vectorizer,matrix),f)
    try:
        import faiss
        from sklearn.preprocessing import normalize
        dense=normalize(matrix).toarray().astype("float32")
        index=faiss.IndexFlatIP(dense.shape[1]); index.add(dense)
        faiss.write_index(index,str(path/"faiss.index"))
        (path/"backend.txt").write_text("faiss")
    except Exception:
        (path/"backend.txt").write_text("tfidf")
    print(f"Indexed {len(docs)} evidence chunks in {path}")

def retrieve(question,index_dir,k=5):
    import pickle
    path=Path(index_dir)
    docs=json.loads((path/"documents.json").read_text())
    with (path/"tfidf.pkl").open("rb") as f: vectorizer,matrix=pickle.load(f)
    q=vectorizer.transform([question]); scores=cosine_similarity(q,matrix)[0]
    ids=np.argsort(scores)[::-1][:k]
    return [docs[i] for i in ids if scores[i]>0]

def load_coco(path): return json.loads(Path(path).read_text(encoding="utf-8"))

def ask(question,index_dir,annotations):
    evidence=retrieve(question,index_dir)
    coco=load_coco(annotations)
    findings={"class_imbalance":audit_class_imbalance(coco),"small_boxes":audit_small_boxes(coco)}
    api_key=os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("No OPENAI_API_KEY set; returning deterministic audit with retrieved evidence.")
        print(json.dumps({"retrieved_evidence":evidence,"python_tool_findings":findings},indent=2))
        return
    from openai import OpenAI
    client=OpenAI(api_key=api_key)
    tools=[
      {"type":"function","function":{"name":"class_imbalance","description":"Compute annotation counts and class imbalance from COCO data.",
       "parameters":{"type":"object","properties":{},"required":[]}}},
      {"type":"function","function":{"name":"small_boxes","description":"Find suspiciously small COCO bounding boxes.",
       "parameters":{"type":"object","properties":{"area_threshold":{"type":"number","default":1024}},"required":[]}}}
    ]
    messages=[{"role":"system","content":"You are a dataset auditor. Ground all claims in retrieved evidence. Use Python tools for computed statistics. Clearly state limitations."},
              {"role":"user","content":f"Question: {question}\nRetrieved evidence:\n"+"\n".join(evidence)}]
    response=client.chat.completions.create(model="gpt-4o-mini",messages=messages,tools=tools,tool_choice="auto")
    msg=response.choices[0].message
    if msg.tool_calls:
        messages.append(msg)
        for call in msg.tool_calls:
            args=json.loads(call.function.arguments or "{}")
            result=audit_class_imbalance(coco) if call.function.name=="class_imbalance" else audit_small_boxes(coco,args.get("area_threshold",1024))
            messages.append({"role":"tool","tool_call_id":call.id,"content":json.dumps(result)})
        response=client.chat.completions.create(model="gpt-4o-mini",messages=messages)
        print(response.choices[0].message.content)
    else: print(msg.content)

def main():
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest="command",required=True)
    b=sub.add_parser("build"); b.add_argument("--annotations",required=True); b.add_argument("--metrics")
    b.add_argument("--index-dir",default="artifacts/audit_index")
    a=sub.add_parser("ask"); a.add_argument("--index-dir",default="artifacts/audit_index")
    a.add_argument("--annotations",required=True); a.add_argument("--question",required=True)
    t=sub.add_parser("tool"); t.add_argument("--annotations",required=True)
    t.add_argument("--tool",choices=["class_imbalance","small_boxes"],required=True)
    t.add_argument("--area-threshold",type=float,default=1024)
    args=p.parse_args()
    if args.command=="build":
        coco=load_coco(args.annotations); build_index(make_documents(coco,args.metrics),args.index_dir)
    elif args.command=="ask": ask(args.question,args.index_dir,args.annotations)
    else:
        coco=load_coco(args.annotations)
        result=audit_class_imbalance(coco) if args.tool=="class_imbalance" else audit_small_boxes(coco,args.area_threshold)
        print(json.dumps(result,indent=2))

if __name__=="__main__": main()
