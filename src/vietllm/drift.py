"""Find Chinese characters in a model's Vietnamese answers.

Samples several answers per Vietnamese prompt with transformers and flags answers that contain Chinese
characters, such as "khi biết汇率 là 1 USD = 25.000 VND".

    vietllm-drift --model outputs/qwen3-8b-qlora-bactrian/merged --bactrian 200 --samples 4

Each output row holds one answer with the Chinese words found and short snippets around them. A summary
is printed at the end. Turn the rows into DPO pairs with ``vietllm-prepare dpo``.
"""

from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path

from vietllm.config import DEFAULT_SYSTEM_PROMPT
from vietllm.prepare_data import from_alpaca, load_bactrian, read_jsonl, write_jsonl

DEFAULT_PROMPTS = Path(__file__).resolve().parents[2] / "data" / "eval" / "prompts_vi.jsonl"

# CJK Unified Ideographs, Extension A and Compatibility Ideographs.
CHINESE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff]+")


# --------------------------------------------------------------------------------------------------
# Detection
# --------------------------------------------------------------------------------------------------


def find_chinese(text: str) -> list[re.Match]:
    return list(CHINESE.finditer(text))


def snippet(text: str, start: int, width: int = 40) -> str:
    return text[max(0, start - width) : start + width].replace("\n", " ")


def score_answer(prompt: dict, messages: list[dict], sample: int, answer: dict) -> dict:
    response = answer["response"]
    matches = find_chinese(response)
    return {
        "category": prompt.get("category", ""),
        "prompt": prompt["prompt"],
        "messages": messages,
        "sample": sample,
        "response": response,
        "finish_reason": answer["finish_reason"],
        "drift": bool(matches),
        "chinese_words": [match.group() for match in matches],
        "snippets": [snippet(response, match.start()) for match in matches[:3]],
    }


# --------------------------------------------------------------------------------------------------
# Generation
# --------------------------------------------------------------------------------------------------


def load_prompts(path: Path, bactrian_count: int, seed: int) -> list[dict]:
    prompts = read_jsonl(path)
    if bactrian_count:
        rows = load_bactrian(bactrian_count, seed)
        prompts += [{"category": "bactrian", "prompt": from_alpaca(row)[0]["content"]} for row in rows]
    return prompts


def build_messages(prompt: dict, system_prompt: str) -> list[dict]:
    system = [{"role": "system", "content": system_prompt}] if system_prompt else []
    return [*system, {"role": "user", "content": prompt["prompt"]}]


def eos_token_ids(model) -> set[int]:
    eos = model.generation_config.eos_token_id
    return set(eos) if isinstance(eos, list) else {eos}


def generate_batch(model, tokenizer, conversations: list[list[dict]], args: argparse.Namespace) -> list[dict]:
    """Return ``samples`` answers per conversation, in order: conversation 0 first, then 1, ..."""
    import torch

    inputs = tokenizer.apply_chat_template(
        conversations,
        add_generation_prompt=True,
        padding=True,
        return_tensors="pt",
        return_dict=True,
        enable_thinking=args.enable_thinking,
    ).to(model.device)
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=True,
            temperature=args.temperature,
            top_p=args.top_p,
            num_return_sequences=args.samples,
            pad_token_id=tokenizer.pad_token_id,
        )
    new_tokens = output[:, inputs["input_ids"].shape[1] :].tolist()
    eos_ids = eos_token_ids(model)
    return [
        {
            "response": tokenizer.decode(ids, skip_special_tokens=True).strip(),
            "finish_reason": "stop" if eos_ids & set(ids) else "length",
        }
        for ids in new_tokens
    ]


def sample_rows(model, tokenizer, prompts: list[dict], args: argparse.Namespace) -> list[dict]:
    rows = []
    for start in range(0, len(prompts), args.batch_size):
        batch = prompts[start : start + args.batch_size]
        conversations = [build_messages(prompt, args.system_prompt) for prompt in batch]
        answers = generate_batch(model, tokenizer, conversations, args)
        for index, answer in enumerate(answers):
            prompt_index = index // args.samples
            rows.append(
                score_answer(batch[prompt_index], conversations[prompt_index], index % args.samples, answer)
            )
        print(f"{min(start + args.batch_size, len(prompts))}/{len(prompts)} prompts done", flush=True)
    return rows


# --------------------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------------------


def count_usable_prompts(rows: list[dict]) -> int:
    """Prompts with at least one clean and one drifted answer: each one can become a DPO pair."""
    flags_by_prompt: dict[str, set[bool]] = {}
    for row in rows:
        flags_by_prompt.setdefault(row["prompt"], set()).add(row["drift"])
    return sum(flags == {True, False} for flags in flags_by_prompt.values())


def print_summary(rows: list[dict], max_examples: int = 10) -> None:
    drifted = [row for row in rows if row["drift"]]
    print(f"Answers: {len(rows)}   with Chinese: {len(drifted)} ({len(drifted) / max(len(rows), 1):.1%})")
    print(f"  cut off at max tokens: {sum(row['finish_reason'] == 'length' for row in rows)}")
    print(f"Prompts usable for DPO (clean and drifted answers): {count_usable_prompts(rows)}")

    total_by_category = Counter(row["category"] for row in rows)
    drift_by_category = Counter(row["category"] for row in drifted)
    print("\nDrift rate by category:")
    for category, total in total_by_category.most_common():
        print(f"  {category or '-'}: {drift_by_category[category]}/{total}")

    print("\nExamples:")
    for row in drifted[:max_examples]:
        print(f"  [{row['category']}] {row['snippets'][0]!r}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="Merged model dir, adapter dir or Hub id")
    p.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS, help="JSONL with 'prompt', 'category'")
    p.add_argument("--bactrian", type=int, default=0, help="Also sample this many Bactrian-X vi prompts")
    p.add_argument("--samples", type=int, default=4, help="Answers per prompt")
    p.add_argument("--batch-size", type=int, default=8, help="Prompts generated together")
    p.add_argument("--temperature", type=float, default=0.9)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--max-new-tokens", type=int, default=1024)
    p.add_argument("--system-prompt", default=DEFAULT_SYSTEM_PROMPT, help="'' to send no system prompt")
    p.add_argument("--enable-thinking", action="store_true", help="Turn on Qwen3 thinking mode")
    p.add_argument("--load-in-4bit", action="store_true", help="Quantize the model (CUDA only)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", type=Path, default=Path("outputs/drift/samples.jsonl"))
    return p


def main() -> None:
    from vietllm.inference import load_for_inference

    args = build_parser().parse_args()
    prompts = load_prompts(args.prompts, args.bactrian, args.seed)
    model, tokenizer = load_for_inference(args.model, args.load_in_4bit)
    # Decoder-only models must be padded on the left to generate a batch.
    tokenizer.padding_side = "left"
    rows = sample_rows(model, tokenizer, prompts, args)
    write_jsonl(rows, args.output)
    print_summary(rows)
    print(f"\nAll answers written to {args.output}")


if __name__ == "__main__":
    main()
