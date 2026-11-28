"""Create the training inputs: one JSONL file for SFT and one for DPO.

``sft`` converts the Vietnamese split of Bactrian-X to ``{"messages": [...]}`` rows.

    vietllm-prepare sft                                  # -> outputs/data/sft_bactrian_vi.jsonl

``dpo`` turns the answers sampled by ``vietllm-drift`` into ``{"prompt", "chosen", "rejected"}`` rows.
For each prompt, a clean answer that ended normally is ``chosen`` and an answer with Chinese characters is
``rejected``. Prompts without both kinds of answer are skipped.

    vietllm-prepare dpo --samples outputs/drift/samples.jsonl     # -> outputs/data/dpo_drift_vi.jsonl

Files go under ``outputs/`` because that folder lives on the persistent volume on RunPod.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from vietllm.data import Message, normalize_text

BACTRIAN_FILE = "hf://datasets/MBZUAI/Bactrian-X/data/vi.json.gz"
DEFAULT_SFT_OUTPUT = Path("outputs/data/sft_bactrian_vi.jsonl")
DEFAULT_DPO_OUTPUT = Path("outputs/data/dpo_drift_vi.jsonl")


def from_alpaca(row: dict[str, Any]) -> list[Message]:
    instruction = normalize_text(row.get("instruction"))
    extra = normalize_text(row.get("input"))
    user = f"{instruction}\n\n{extra}" if extra else instruction
    return [
        {"role": "user", "content": user},
        {"role": "assistant", "content": normalize_text(row["output"])},
    ]


def load_bactrian(max_samples: int | None = None, seed: int = 42):
    from datasets import load_dataset

    dataset = load_dataset("json", data_files=BACTRIAN_FILE, split="train")
    if max_samples is not None and max_samples < len(dataset):
        dataset = dataset.shuffle(seed=seed).select(range(max_samples))
    return dataset


def is_good_chosen(row: dict, min_chars: int) -> bool:
    # A cut-off or near-empty answer has no drift either, but it must not be taught as the good answer.
    return not row["drift"] and row["finish_reason"] == "stop" and len(row["response"]) >= min_chars


def make_pairs(rows: list[dict], min_chars: int) -> list[dict]:
    rows_by_prompt: dict[str, list[dict]] = {}
    for row in rows:
        key = json.dumps(row["messages"], ensure_ascii=False)
        rows_by_prompt.setdefault(key, []).append(row)

    pairs = []
    for group in rows_by_prompt.values():
        chosen = next((row for row in group if is_good_chosen(row, min_chars)), None)
        rejected = next((row for row in group if row["drift"]), None)
        if chosen and rejected:
            pairs.append(
                {"prompt": chosen["messages"], "chosen": chosen["response"], "rejected": rejected["response"]}
            )
    return pairs


def write_jsonl(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def run_sft(args: argparse.Namespace) -> None:
    dataset = load_bactrian(args.max_samples, args.seed)
    rows = [{"messages": from_alpaca(row)} for row in dataset]
    write_jsonl(rows, args.output)
    print(f"Wrote {len(rows)} SFT rows to {args.output}")


def run_dpo(args: argparse.Namespace) -> None:
    pairs = make_pairs(read_jsonl(args.samples), args.min_chars)
    write_jsonl(pairs, args.output)
    print(f"Wrote {len(pairs)} DPO pairs to {args.output}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    sft = sub.add_parser("sft", help="Bactrian-X vi -> SFT messages JSONL")
    sft.add_argument("--max-samples", type=int, default=None, help="Keep a random subset of this size")
    sft.add_argument("--seed", type=int, default=42)
    sft.add_argument("--output", type=Path, default=DEFAULT_SFT_OUTPUT)

    dpo = sub.add_parser("dpo", help="vietllm-drift samples -> DPO pairs JSONL")
    dpo.add_argument("--samples", type=Path, required=True, help="Output file of vietllm-drift")
    dpo.add_argument("--min-chars", type=int, default=20, help="Shortest answer allowed as 'chosen'")
    dpo.add_argument("--output", type=Path, default=DEFAULT_DPO_OUTPUT)
    return p


def main() -> None:
    args = build_parser().parse_args()
    if args.cmd == "sft":
        run_sft(args)
    else:
        run_dpo(args)


if __name__ == "__main__":
    main()
