# Intelligent Vision Dataset Curation & AI Auditing

An end-to-end AI/ML engineering assignment implementation covering:
1. Playwright image collection and Grounding DINO zero-shot box annotation.
2. COCO dataset parsing, OpenCV transforms, a custom PyTorch CNN, manual training loop, early stopping, scheduler and TensorBoard.
3. A retrieval-augmented dataset auditor with a vector index and Python analysis tools.

> **Important:** This repository contains runnable pipelines, not pre-generated assignment results. Run collection/training in an environment with internet access and (for efficient Grounding DINO inference) a compatible GPU. The scripts never fabricate image counts, annotations, metrics, or demo outputs.

## Dataset target
Default prompt: `industrial robotic arm`. Change `--query` to another category if desired.

## Architecture
```text
Web pages
   |
   v
Playwright image URL discovery ---> downloaded images
                                      |
                                      v
                         Grounding DINO zero-shot boxes
                                      |
                                      v
                              COCO instances.json
                                      |
                         OpenCV transforms + Dataset
                                      |
                                      v
                          Custom CNN + training loop
                                      |
                         TensorBoard metrics + samples
                                      |
                                      v
                       COCO + metrics ingestion/chunks
                                      |
                                      v
                         FAISS (or local fallback) index
                                      |
                                      v
                       LLM auditor + Python tools
```

## Repository layout
```text
.
├── collect_and_annotate.py
├── dataset.py
├── train.py
├── llm_auditor.py
├── requirements.txt
├── README.md
├── config.yaml
├── tests/
│   └── test_coco.py
├── scripts/
│   └── validate_coco.py
├── data/
│   ├── images/.gitkeep
│   └── annotations/.gitkeep
├── models/.gitkeep
└── runs/.gitkeep
```

## Setup
Python 3.10 or 3.11 is recommended.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
playwright install chromium
```

Install PyTorch appropriate for your machine from https://pytorch.org/get-started/locally/ if the pinned CPU/CUDA wheel does not match your system.

Grounding DINO is loaded through Hugging Face Transformers. The first run downloads model weights. Review the model card/license and terms before use.

## Phase 1 — collect and annotate
The collector searches image-result pages using Playwright, extracts candidate image URLs, downloads valid images, then uses Grounding DINO to detect the requested text prompt.

```bash
python collect_and_annotate.py --query "industrial robotic arm" --target-count 150
```

Useful options:
```bash
python collect_and_annotate.py --query "circuit board" --target-count 150 \
  --output-dir data --box-threshold 0.30 --text-threshold 0.25
```

Output:
- `data/images/`: downloaded images
- `data/annotations/instances.json`: COCO-format annotations

The web page layout and image-provider policies can change. Only collect images you are permitted to use; respect site terms, robots policies, copyright, rate limits and access controls. For a controlled dataset, point the pipeline at URLs you have rights to use.

Validate:
```bash
python scripts/validate_coco.py --annotation data/annotations/instances.json \
  --image-dir data/images
```

## Phase 2 — train custom CNN
The COCO parser converts each image into a multi-label presence vector for the categories found in that image. The custom CNN predicts category presence. This is an image-level classification baseline derived from object-detection annotations; it is **not** a bounding-box detector. This explicit scope keeps the custom architecture honest and trainable without claiming detector functionality.

```bash
python train.py --annotations data/annotations/instances.json \
  --image-dir data/images --epochs 20 --batch-size 8
```

TensorBoard:
```bash
tensorboard --logdir runs
```

Model checkpoint is saved to `models/best_model.pt`. Training metrics are saved to `runs/training_metrics.jsonl`; augmented sample images are logged to TensorBoard.

## Phase 3 — RAG data auditor
The auditor ingests the COCO file and optional training metrics. It builds a FAISS index when available and falls back to a lightweight local TF-IDF retrieval index if FAISS cannot be imported.

Set an API key only if you want natural-language LLM answers:
```bash
# PowerShell
$env:OPENAI_API_KEY="your-key"
# macOS/Linux
export OPENAI_API_KEY="your-key"
```

Build and query:
```bash
python llm_auditor.py build --annotations data/annotations/instances.json \
  --metrics runs/training_metrics.jsonl --index-dir artifacts/audit_index

python llm_auditor.py ask --index-dir artifacts/audit_index \
  --question "Which categories are imbalanced, and are there suspiciously small boxes?"
```

Two deterministic Python-tool scenarios (no API key required):
```bash
python llm_auditor.py tool --annotations data/annotations/instances.json --tool class_imbalance
python llm_auditor.py tool --annotations data/annotations/instances.json --tool small_boxes
```

The `ask` command uses an LLM only when `OPENAI_API_KEY` is set; otherwise it returns retrieved evidence plus deterministic audit findings. The LLM is instructed to ground claims in retrieved context and use the available Python analysis tools when configured.

## Reproducibility
- Set `--seed` in `train.py`.
- Dependencies are version-pinned in `requirements.txt`.
- Training writes epoch metrics and the best validation checkpoint.
- Use the same dataset, package versions, seed, and device for comparable runs.

## Tests
```bash
pytest -q
```

## Deliverables mapping
| Assignment deliverable | Implementation |
|---|---|
| `collect_and_annotate.py` | Playwright + Grounding DINO collector |
| `dataset.py` | COCO parser + OpenCV preprocessing + PyTorch Dataset |
| `train.py` | Custom CNN + manual training loop + scheduler + early stopping + TensorBoard |
| `llm_auditor.py` | Retrieval pipeline + Python audit tools + optional LLM tool calling |
| `requirements.txt` | Pinned direct dependencies |
| `README.md` | Setup, architecture, commands and demo instructions |

## Before submission
1. Run the collector and verify at least 150 valid images.
2. Validate `instances.json`.
3. Complete a training run and retain actual TensorBoard logs/checkpoint.
4. Run both tool scenarios and save their actual outputs.
5. Add a short end-to-end demo transcript to this README.
6. Ensure you have permission to share the dataset and model weights.
7. Push to a **private** GitHub repository and invite the reviewer as a collaborator.

Do not commit API keys, private credentials, copyrighted images without permission, or large model weights unless the reviewer requests them.
