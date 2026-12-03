# Cloud-AI

Cloud is a small conversational language model that you can train and run locally. Its model starts with randomly initialized weights and performs inference using its own code and checkpoint—there is no API call, hosted model, or other AI required at runtime.

> **What this starter is:** a minimal, byte-level GPT-style model and training pipeline. It is not a pretrained assistant. It will only learn useful responses if you train it on enough suitable text, and a tiny model trained on a small dataset will have limited abilities.

## Requirements

- Python 3.10+
- PyTorch (CPU works; a CUDA-enabled PyTorch install is useful for faster training)

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Prepare training data

Create `data/conversations.jsonl` with one JSON object per line. Each object needs a `user` and `assistant` string:

```json
{"user":"Hi!","assistant":"Hello! What would you like to talk about?"}
{"user":"What is the Moon?","assistant":"The Moon is Earth's natural satellite."}
```

A small example file is included at `data/conversations.example.jsonl`. For useful results, use a much larger, varied, high-quality dataset. Check the dataset's license, privacy, and usage terms before training. You can prepare examples from public-domain or appropriately licensed material, or generate/curate training examples with another model offline. Only the resulting text is used here: Cloud does not load or call that model when chatting.

### Download a larger conversational dataset

The optional CoQA helper downloads the official training JSON and converts it into Cloud's JSONL format. By default it keeps only the Wikipedia-source stories to avoid silently mixing the dataset's different source corpora:

```bash
python scripts/download_coqa.py
```

This writes `data/coqa-wikipedia.jsonl` and caches the original download under `data/downloads/`. To train on it:

```bash
python train.py --data data/coqa-wikipedia.jsonl --out checkpoints/cloud-coqa.pt --steps 5000
```

The helper does not download data during training or chat. Review `data/ATTRIBUTION.md` and the current dataset/source terms before using or redistributing the resulting model. Other CoQA sources can have different terms; use `--sources` only after checking those terms. The default story excerpt is 800 characters around the annotated answer where possible; use `--context-chars` to adjust it. This is a question-answer dataset, not a polished general-assistant dialogue corpus, and will not by itself make this small model a capable general assistant.

## Train Cloud from scratch

```bash
python train.py --data data/conversations.jsonl --out checkpoints/cloud.pt
```

Training defaults to a compact 4-layer, 128-dimensional model. Example options:

```bash
python train.py --data data/conversations.jsonl --out checkpoints/cloud.pt \
  --steps 5000 --block-size 256 --layers 4 --heads 4 --embedding 128 --batch-size 32
```

Training starts from random weights; no pretrained model is downloaded. The checkpoint contains Cloud's architecture settings and learned weights. Increase training steps or model size only if you have enough data and compute. For larger models, the embedding size must be divisible by the number of attention heads.

## Chat locally

```bash
python chat.py --model checkpoints/cloud.pt
```

The chat program loads only the local checkpoint and PyTorch. It does not connect to a model service or use another AI as its brain. Type `exit` or `quit` to end the session.

## How it works / limitations

- `cloud_ai.py` implements a causal Transformer language model and byte encoding directly in PyTorch.
- `train.py` learns next-byte predictions from the conversation pairs you provide.
- `chat.py` samples a response from the locally trained model.
- Byte-level encoding keeps the tokenizer simple, but this tiny starter is less capable than modern large language models. It may produce incorrect, repetitive, or malformed answers. It has no built-in internet access, persistent memory, or factuality guarantee.
- This project is an educational starting point, not a claim that a small dataset can reproduce the breadth of a large pretrained assistant.

## Files

- `cloud_ai.py` — model, byte encoding, sampling, and checkpoint loading
- `train.py` — training command
- `chat.py` — interactive local chat
- `scripts/download_coqa.py` — optional CoQA download and conversion helper
- `data/conversations.example.jsonl` — tiny example dataset (for smoke testing only)
