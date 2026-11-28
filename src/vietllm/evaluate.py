"""Run Vietnamese benchmarks with lm-evaluation-harness (transformers backend).

Needs ``uv sync --extra eval``. Use it to check that fine-tuning did not hurt the model.

    vietllm-eval --model outputs/qwen3-8b-qlora-bactrian/merged --tasks arc_vi,hellaswag_vi,m_mmlu_vi

Task names change between lm-eval releases; list yours with ``lm_eval --tasks list | grep vi``.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys

DEFAULT_TASKS = "arc_vi,hellaswag_vi,m_mmlu_vi"


def lm_eval_model_args(model_path: str) -> str:
    if not os.path.isfile(os.path.join(model_path, "adapter_config.json")):
        return f"pretrained={model_path},dtype=bfloat16"
    from peft import PeftConfig

    base = PeftConfig.from_pretrained(model_path).base_model_name_or_path
    return f"pretrained={base},peft={model_path},dtype=bfloat16"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="Merged model dir, adapter dir or Hub id")
    p.add_argument("--tasks", default=DEFAULT_TASKS)
    p.add_argument("--output", default="reports/benchmark")
    p.add_argument("--limit", type=int, default=None, help="Examples per task (quick sanity runs)")
    p.add_argument("--apply-chat-template", action="store_true")
    args = p.parse_args()

    if shutil.which("lm_eval") is None:
        sys.exit("lm_eval not found: uv sync --extra eval")
    cmd = [
        "lm_eval",
        "--model",
        "hf",
        "--model_args",
        lm_eval_model_args(args.model),
        "--tasks",
        args.tasks,
        "--batch_size",
        "auto",
        "--output_path",
        args.output,
    ]
    if args.apply_chat_template:
        cmd.append("--apply_chat_template")
    if args.limit:
        cmd += ["--limit", str(args.limit)]
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
