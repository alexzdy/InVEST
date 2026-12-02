# 🎉 AAAI 2027 | InVEST: Steering from Internal Visual Evidence to Mitigate Hallucinations in Large Vision-Language Models

This repository contains the code needed to reproduce the
InVEST. InVEST is training-free: it constructs
visual evidence from the current image--instruction pair and performs bounded,
event-triggered hidden-state repair during one multimodal prefill and native
KV-cached decoding.

## Files

- `invest.py`: complete standalone InVEST implementation, including the
  efficient persistent-decoding path.
- `run_mme.py`: MME inference and paired accuracy/accuracy+ scoring.
- `requirements.txt`: tested Python dependencies.

No private data, checkpoints, machine-specific paths, or author information
are included.

## Setup

The tested environment uses Linux, Python 3.10, PyTorch 2.1.2, and one CUDA
GPU. A GPU with enough memory for FP16 LLaVA-1.5-7B is required.

```bash
conda create -n invest python=3.10 -y
conda activate invest
pip install -r requirements.txt

git clone https://github.com/haotian-liu/LLaVA.git ../LLaVA
git -C ../LLaVA checkout 24fa1d065bbeac8a145a796ab7218c6945a2536e
pip install -e ../LLaVA --no-deps
```

Download the 2,374-row MME evaluation set:

```bash
huggingface-cli download lmms-lab/MME \
  --repo-type dataset \
  --local-dir data/MME
```

The default model identifier is `liuhaotian/llava-v1.5-7b`; Hugging Face
downloads it automatically on first use. A local checkpoint can instead be
provided with `--model-path`.

## Reproduce MME

Run the full deterministic evaluation:

```bash
CUDA_VISIBLE_DEVICES=0 python run_mme.py \
  --dataset-path data/MME \
  --output-dir outputs/mme
```

The command writes `outputs/mme/predictions.json` and
`outputs/mme/scores.json`. Interrupted inference can be continued by adding
`--resume`. To check installation on one complete MME pair, add `--limit 2`.
Existing predictions can be rescored without loading the model:

```bash
python run_mme.py --output-dir outputs/mme --score-only
```

The paper configuration is fixed in `invest.py`: prompt quantile 0.90,
repair strength 0.15, update cap 0.12, greedy decoding, and at most 16 new
tokens per MME question. The expected full-set result is:

| Model and method | Perception | Cognition | MME |
|---|---:|---:|---:|
| LLaVA-1.5-7B, vanilla | 1511.6 | 355.7 | 1867.34 |
| LLaVA-1.5-7B, InVEST | 1518.4 | 372.9 | 1891.24 |

This is a **+23.90** point improvement over the unmodified backbone. Small
numeric differences may arise from CUDA kernels or dependency changes; use
the pinned versions above for the reported setting.

## Notes

- `invest.py` is self-contained and does not import another method file.
- The implementation supports batch size one and greedy generation.
- Model parameters remain frozen; no calibration set or extra multimodal
  forward pass is used.
- Citation and author metadata are intentionally omitted during anonymous
  review.
