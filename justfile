# Loads HF_TOKEN, WANDB_API_KEY, RUNPOD_API_KEY, VIETLLM_IMAGE from .env when it exists.
set dotenv-load := true
# Pass recipe arguments as "$@" so quoted or empty values (--system-prompt '') survive.
set positional-arguments := true

IMAGE := env("VIETLLM_IMAGE", "vietllm:latest")
TORCH_EXTRA := "cu126"

SFT_CONFIG := "configs/sft/qwen3-8b-qlora-bactrian.yaml"
DPO_CONFIG := "configs/dpo/qwen3-8b-dpo.yaml"
SFT_MODEL := "outputs/qwen3-8b-qlora-bactrian/merged"
DPO_MODEL := "outputs/qwen3-8b-dpo/merged"
SAMPLES := "outputs/drift/samples.jsonl"

# list recipes
default:
    @just --list --unsorted

# ---- pipeline (extra args are passed through, e.g. `just sft --max_steps 50`) ----

# 1. Bactrian-X vi -> outputs/data/sft_bactrian_vi.jsonl
prepare-sft *args:
    uv run vietllm-prepare sft "$@"

# 2. SFT on Qwen3-8B (QLoRA, one GPU)
sft *args:
    bash scripts/train.sh {{SFT_CONFIG}} "$@"

# 3. sample answers from the SFT model and flag Chinese characters
drift *args:
    uv run vietllm-drift --model {{SFT_MODEL}} --bactrian 2000 --output {{SAMPLES}} "$@"

# 4. drift samples -> outputs/data/dpo_drift_vi.jsonl
prepare-dpo *args:
    uv run vietllm-prepare dpo --samples {{SAMPLES}} "$@"

# 5. DPO on top of the SFT model
dpo *args:
    bash scripts/train.sh {{DPO_CONFIG}} "$@"

# run steps 1 to 5 in order
pipeline: prepare-sft sft drift prepare-dpo dpo

# ---- after training ----

# chat with a model (default: the DPO model)
chat model=DPO_MODEL:
    uv run vietllm-chat --model {{model}} --enable-thinking false

# Vietnamese benchmarks with lm-eval (default: the DPO model)
eval model=DPO_MODEL:
    uv run vietllm-eval --model {{model}}

# ---- RunPod ----

# list RunPod GPU types
pod-gpus:
    uv run cloud/runpod/launch_pod.py --list-gpus

# start an idle pod to SSH into, e.g. `just pod "NVIDIA RTX A6000"`
pod gpu="NVIDIA GeForce RTX 4090":
    uv run cloud/runpod/launch_pod.py --image {{IMAGE}} --gpu "{{gpu}}"

docker-build:
    docker build --platform linux/amd64 --build-arg TORCH_EXTRA={{TORCH_EXTRA}} -f docker/Dockerfile -t {{IMAGE}} .

docker-push: docker-build
    docker push {{IMAGE}}

# ---- local (Mac) ----

# dev install (macOS / CPU / default CUDA torch) + dev tools
install:
    uv sync --extra tracking

# GPU box: pick the torch CUDA build (just TORCH_EXTRA=cu132 install-gpu)
install-gpu:
    uv sync --no-dev --extra tracking --extra {{TORCH_EXTRA}}

# tiny end-to-end SFT + merge + DPO run (downloads a few-MB model)
smoke:
    uv run python -m vietllm.train_sft --config configs/sft/smoke-test.yaml
    uv run python -m vietllm.train_dpo --config configs/dpo/smoke-test.yaml

# real LoRA fine-tune of Qwen3-0.6B on Bactrian-X vi using the Mac GPU (MPS), ~7 min
mac-test:
    test -f outputs/data/sft_bactrian_vi.jsonl || uv run vietllm-prepare sft
    uv run python -m vietllm.train_sft --config configs/sft/mac-qwen3-0.6b.yaml

# chat with the model from `just mac-test`
mac-chat:
    uv run vietllm-chat --model outputs/mac-qwen3-0.6b/merged --enable-thinking false

# ---- dev ----

# fast unit tests (no downloads)
test:
    uv run pytest -m "not slow" -q

lint:
    uv run ruff check src tests cloud
    uv run ruff format --check src tests cloud

format:
    uv run ruff format src tests cloud
    uv run ruff check --fix src tests cloud

# re-resolve uv.lock after editing pyproject.toml
lock:
    uv lock

# bump every dependency to the newest allowed version
upgrade:
    uv lock --upgrade
