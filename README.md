# Finetune-VietLLM

Fine-tune **Qwen3-8B** for Vietnamese on one RunPod GPU: SFT first, then DPO to stop the model from putting
Chinese words inside Vietnamese answers (for example "khi biết汇率 là 1 USD = 25.000 VND").

Built on TRL 1.x, transformers 5, PEFT and QLoRA. Every config also runs on a Mac (MPS) for quick tests.

## The pipeline

```
Bactrian-X vi ──vietllm-prepare sft──▶ SFT JSONL ──train SFT──▶ SFT model
                                                                   │
                     DPO JSONL ◀──vietllm-prepare dpo── samples ◀──vietllm-drift
                         │
                     train DPO ──▶ final model
```

| Step | Command | Output |
|---|---|---|
| 1. SFT data | `just prepare-sft` | `outputs/data/sft_bactrian_vi.jsonl` |
| 2. SFT | `just sft` | `outputs/qwen3-8b-qlora-bactrian/merged` |
| 3. Sample answers | `just drift` | `outputs/drift/samples.jsonl` |
| 4. DPO data | `just prepare-dpo` | `outputs/data/dpo_drift_vi.jsonl` |
| 5. DPO | `just dpo` | `outputs/qwen3-8b-dpo/merged` |

`just pipeline` runs the 5 steps in order. `just` with no argument lists every recipe. Extra arguments go to the
underlying command, and they win over the defaults:

```bash
just sft --max_steps 50                 # short test run
just drift --bactrian 200 --samples 2   # fewer prompts, fewer answers
just prepare-sft --max-samples 5000     # smaller SFT set
```

All generated files live under `outputs/`. On RunPod that folder is on the persistent volume, so it survives a pod
restart.

## Dataset input

There is one format per task. Both are JSONL files.

**SFT**: one conversation per line.

```json
{"messages": [{"role": "user", "content": "Thủ đô của Việt Nam là gì?"}, {"role": "assistant", "content": "Thủ đô của Việt Nam là Hà Nội."}]}
```

**DPO**: a prompt, a good answer and a bad answer. Each field is a string or a list of messages.

```json
{"prompt": "Giải thích hiện tượng El Niño.", "chosen": "El Niño là hiện tượng nước biển ấm lên...", "rejected": "El Niño là hiện tượng 海水 ấm lên bất thường..."}
```

Small examples are in [data/examples/](data/examples/). When the data is loaded, text is NFC-normalised, the
Vietnamese system prompt is added where there is none, exact duplicates are removed and a small eval split is held
out. In a config:

```yaml
datasets:
  - path: outputs/data/sft_bactrian_vi.jsonl
    max_samples: 20000        # optional: random subset
    system_prompt: "..."      # optional: override the default system prompt
```

### How the DPO pairs are made

`vietllm-drift` samples several answers per prompt (4 by default, temperature 0.9) and flags an answer when it
contains Chinese characters. Other scripts (Greek letters in math, Japanese kana, Korean) and English words are not
flagged: on base Qwen3-0.6B they were almost always false positives (movie titles, code, `[Your Name]`).
The run prints the share of answers with Chinese and some examples. `vietllm-prepare dpo` then keeps prompts
that have both kinds of answer. A clean answer that ended normally becomes `chosen`, and an answer with Chinese
becomes `rejected`. The pair's prompt is the exact system and user messages used for sampling.

Tips if you find few answers with Chinese: try `just drift --system-prompt ''`, `--max-new-tokens 2048` or `--temperature 1.0`.

## Setup

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh     # once
brew install just                                    # once (Mac)

uv sync --extra tracking                             # Mac / CPU
uv sync --extra tracking --extra cu126               # GPU, NVIDIA driver >= 525
cp .env.example .env                                 # add HF_TOKEN, WANDB_API_KEY, RUNPOD_API_KEY
```

Extras: `tracking` (W&B, TensorBoard), `eval` (lm-evaluation-harness), `cu126` / `cu132` (torch CUDA build).

## Testing on a Mac

```bash
just smoke        # tiny model, SFT + merge + DPO in ~30 s
just mac-test     # real LoRA run: Qwen3-0.6B on 2,000 Bactrian-X rows, ~7 min on an M3 Max
just mac-chat     # chat with the result
```

Without CUDA, CUDA-only options are swapped automatically and logged as `[mps] field -> value`. QLoRA becomes
plain LoRA, Liger kernels and FlashAttention are turned off, and 8-bit optimizers become `adamw_torch`. Force a
device with `VIETLLM_DEVICE=cpu`.

## Running on RunPod

### 1. Build and push the image

```bash
just docker-push        # image name from VIETLLM_IMAGE in .env
```

The image is built from `uv.lock`, so it has exactly the versions you tested locally.

### 2. Start a pod

Idle pod that you SSH into (best for the full pipeline):

```bash
just pod-gpus                       # list GPU types
just pod                            # RTX 4090 by default
just pod "NVIDIA RTX A6000"         # another GPU
```

The recipes read `RUNPOD_API_KEY`, `HF_TOKEN`, `WANDB_API_KEY` and `VIETLLM_IMAGE` from `.env`.

Then run the `just` steps above in the pod, from `/opt/vietllm` (the `outputs` folder there points to the
volume). Use `tmux` so a lost SSH session does not stop training. The image sets `UV_NO_SYNC=1`, so `uv run` never
swaps the installed CUDA torch, and the `eval` extra is already installed.

Pod that trains one config and stops itself (the data file must already exist on the volume):

```bash
uv run cloud/runpod/launch_pod.py --image ghcr.io/<you>/vietllm:latest \
    --config configs/sft/qwen3-8b-qlora-bactrian.yaml --auto-stop
```

* `--network-volume-id <id> --data-center-id <dc>` keeps outputs and the model cache across pods. With
  `resume: auto` a new pod continues from the last checkpoint.
* Entrypoint env vars: `CONFIG`, `EXTRA_ARGS`, `HF_TOKEN`, `WANDB_API_KEY`, `AUTO_STOP`, `TORCH_EXTRA`, `WORKSPACE`.
  The training log goes to `/workspace/outputs/train-<timestamp>.log`.

### Which GPU?

| Recipe | VRAM | Example GPUs |
|---|---|---|
| Qwen3-8B QLoRA SFT / DPO, 2k context | ~16–22 GB | RTX 4090, L4, A5000 |
| `vietllm-drift` on Qwen3-8B in bf16 | ~20 GB+ | RTX 4090, A6000, L40S |

Out of memory? Lower `per_device_train_batch_size` (and raise `gradient_accumulation_steps`) or `max_length`.
For sampling, lower `--batch-size` or add `--load-in-4bit`.

## After training

```bash
just chat                                      # chat with the DPO model
just chat outputs/qwen3-8b-qlora-bactrian/merged    # chat with the SFT model
just eval                                      # arc_vi, hellaswag_vi, m_mmlu_vi
uv run vietllm-merge --adapter outputs/qwen3-8b-dpo --output outputs/qwen3-8b-vi --push-to-hub <you>/qwen3-8b-vi
```

On a Mac, install lm-eval first with `uv sync --extra tracking --extra eval`.

To measure the DPO effect, sample both models on new prompts (another `--seed`) and compare the two drift rates:

```bash
just drift --seed 7 --output outputs/drift/sft_test.jsonl
just drift --seed 7 --output outputs/drift/dpo_test.jsonl --model outputs/qwen3-8b-dpo/merged
```

The benchmark scores should stay about the same.

## Development

```bash
just test                 # unit tests
just lint
uv run pytest -m slow     # end-to-end smoke test (downloads a few MB)
```

## Project layout

```
configs/sft/      qwen3-8b-qlora-bactrian.yaml (RunPod), mac-qwen3-0.6b.yaml, smoke-test.yaml
configs/dpo/      qwen3-8b-dpo.yaml (RunPod), smoke-test.yaml
src/vietllm/      prepare_data.py  drift.py  data.py  config.py  modeling.py  device.py
                  train_sft.py  train_dpo.py  merge.py  inference.py  evaluate.py
data/examples/    small SFT and DPO examples
data/eval/        Vietnamese prompts used by vietllm-drift
scripts/train.sh  runs SFT or DPO from a config
docker/, cloud/   RunPod image, entrypoint and pod launcher
```
