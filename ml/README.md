# KnowMyBank — Stage 2 ML Pipeline (Kaggle + Unsloth + `Qwen3-1.7B` LoRA)

Stage 2 trains a single shared base model (**`Qwen/Qwen3-1.7B`**, non-thinking mode `enable_thinking=False`) with two task-specific LoRA adapters for local `llama.cpp` serving (`llama-server --lora`):

- **`adapter-router`** (`max_seq_length=2048`): Datasets B + C (variant resolution, Hinglish disambiguation, strict tool-calling JSON — zero LLM arithmetic)
- **`adapter-extractor-synth`** (`max_seq_length=4096`): Datasets A + D (MITC/SOC/KFS page extraction with verbatim excerpts + grounded Pinecone synthesis, conflict precedence, and abstention)

## Locked Configuration
| Setting | Value |
| :--- | :--- |
| Base model | `Qwen/Qwen3-1.7B` (`enable_thinking=False`) |
| Model layout | Shared base + 2 LoRA adapters (`llama-server --lora`) |
| OOD holdout banks | `KOTAK` + `HSBC` (zero-shot extraction & synthesis eval) |
| Label bootstrapping | Option 1: offline frontier teacher drafts + programmatic verification + 400-page human gold queue |
| Pinecone clean namespace | `knowmybank-docs` / `indian-banks-v2` (`indian-banks-v1` untouched for rollback) |
| Embeddings | `BAAI/bge-small-en-v1.5` (`384`-d via FastEmbed) |
| Artifact storage | Private Hugging Face Hub repo |

## End-to-End Runbook

### 1. Stage 0 — Curate corpus (Docker Python 3.12)
```bash
docker run --rm --entrypoint python -u $(id -u):$(id -g) \
  -v "$PWD":/workspace -w /workspace -e PYTHONPATH=/workspace \
  knowmybank-data-extraction:latest \
  -m ml.datasets.curate
```

### 2. Publish clean Pinecone namespace `indian-banks-v2`
Copies only curated vectors bit-for-bit from `indian-banks-v1` → `indian-banks-v2` (leaves `v1` untouched):
```bash
docker run --rm --entrypoint python -u $(id -u):$(id -g) \
  --env-file data-extraction/.env \
  -v "$PWD":/workspace -w /workspace -e PYTHONPATH=/workspace \
  knowmybank-data-extraction:latest \
  -m ml.datasets.publish_pinecone_v2
```

### 3. Build Stage 1 datasets & prompt queues
```bash
# Dataset A queues + 400-page stratified human gold queue (300 in-dist + 100 KOTAK/HSBC)
docker run --rm --entrypoint python -u $(id -u):$(id -g) \
  -v "$PWD":/workspace -w /workspace -e PYTHONPATH=/workspace \
  knowmybank-data-extraction:latest -m ml.datasets.build_extraction

# Datasets B + C (rule-verified resolver & tool-calling router)
docker run --rm --entrypoint python -u $(id -u):$(id -g) \
  -v "$PWD":/workspace -w /workspace -e PYTHONPATH=/workspace \
  knowmybank-data-extraction:latest -m ml.datasets.build_router

# Dataset D (live Pinecone indian-banks-v2 top-k contexts + abstention + counterfactuals + conflicts)
docker run --rm --entrypoint python -u $(id -u):$(id -g) \
  --env-file data-extraction/.env \
  -v "$PWD":/workspace -w /workspace -e PYTHONPATH=/workspace \
  knowmybank-data-extraction:latest -m ml.datasets.build_synthesis
```

### 4. Option 1 offline teacher drafting (NVIDIA NIM `nemotron-3.5-lightning-30b-a3b`)
Configured defaults: `base_url=https://integrate.api.nvidia.com/v1`, `model=nvidia/nemotron-3.5-lightning-30b-a3b`, `api_key_env=NVIDIA_API_KEY`, `--rpm 30` (with HTTP `429 Retry-After` + exponential backoff + automatic resume). Never commit API keys or put them inside Kaggle:
```bash
export NVIDIA_API_KEY="nvapi-..."

# Smoke test 5 pages first (check pass rate & latency)
docker run --rm --entrypoint python -u $(id -u):$(id -g) \
  -e NVIDIA_API_KEY="$NVIDIA_API_KEY" \
  -v "$PWD":/workspace -w /workspace -e PYTHONPATH=/workspace \
  knowmybank-data-extraction:latest \
  -m ml.datasets.teacher_bootstrap draft \
  --task extraction \
  --prompts /workspace/ml/work/dataset_a/teacher_prompts_dataset_a.jsonl \
  --raw-responses /workspace/ml/work/dataset_a/raw_teacher_a.jsonl \
  --accepted /workspace/ml/work/dataset_a/accepted_all.jsonl \
  --rejected /workspace/ml/work/dataset_a/rejected_a.jsonl \
  --rpm 30 --limit 5

# Full Dataset D (300 live Pinecone indian-banks-v2 contexts)
docker run --rm --entrypoint python -u $(id -u):$(id -g) \
  -e NVIDIA_API_KEY="$NVIDIA_API_KEY" \
  -v "$PWD":/workspace -w /workspace -e PYTHONPATH=/workspace \
  knowmybank-data-extraction:latest \
  -m ml.datasets.teacher_bootstrap draft \
  --task synthesis \
  --prompts /workspace/ml/work/dataset_d/synthesis_prompt_queue.jsonl \
  --raw-responses /workspace/ml/work/dataset_d/raw_teacher_d.jsonl \
  --accepted /workspace/ml/work/dataset_d/accepted_all.jsonl \
  --rejected /workspace/ml/work/dataset_d/rejected_d.jsonl \
  --rpm 30
```
Split accepted Dataset A/D JSONL with `ml.datasets.split.assign_group_split` (grouped by `content_sha256`, holding out `KOTAK` + `HSBC`), then verify the 400-page `human_gold_queue_400.jsonl` sample.

### 5. Package private Kaggle Dataset (zero secrets)
```bash
docker run --rm --entrypoint python -u $(id -u):$(id -g) \
  -v "$PWD":/workspace -w /workspace -e PYTHONPATH=/workspace \
  knowmybank-data-extraction:latest -m ml.datasets.package_kaggle
```
Upload `ml/dist/kmb-slm-dataset-v1/` as a **private** Kaggle Dataset named `knowmybank-slm-v1`.

### 6. Train & export on Kaggle (T4 × 2, `fp16=True`, `bf16=False`)
Add Kaggle Secrets: `HF_TOKEN` (write access to your **private** HF Hub repo) and optionally `WANDB_API_KEY`.
1. Run `ml/kaggle/01_sft_train.ipynb` with `TASK = "router"`, then again with `TASK = "extractor_synth"`.
2. *(Optional)* Run `ml/kaggle/02_dpo_grounding.ipynb` on preference pairs to tighten abstention & authority precedence.
3. Run `ml/kaggle/03_eval_and_export_gguf.ipynb` in a fresh session to merge FP16 weights, run frozen checks, export **`Q8_0`** / **`Q4_K_M`** GGUFs + GGUF LoRA adapters, and push to your private HF Hub repo.

### 7. Verify locally against `llama-server`
```bash
llama-server -m Qwen3-1.7B-Q8_0.gguf --lora adapter-router-f16.gguf --port 8080
python -m ml.evals.run_eval --bucket router --input ml/dist/kmb-slm-dataset-v1/eval_frozen/router_test_ood.jsonl --output ml/work/eval_router_ood.json
```

### Tests
```bash
docker run --rm --entrypoint python -v "$PWD":/workspace -w /workspace -e PYTHONPATH=/workspace \
  knowmybank-data-extraction:latest -m ml.tests.test_ml_pipeline
```
