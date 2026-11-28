"""Load the training JSONL files and turn them into TRL's conversational formats.

Input rows (create them with ``vietllm-prepare``):

* SFT  -> ``{"messages": [{"role": ..., "content": ...}, ...]}``
* DPO  -> ``{"prompt": ..., "chosen": ..., "rejected": ...}`` as strings or as message lists

Output rows:

* SFT  -> ``{"messages": [...]}``
* DPO  -> ``{"prompt": [...], "chosen": [{"role": "assistant", ...}], "rejected": [...]}``
"""

from __future__ import annotations

import hashlib
import json
import logging
import unicodedata
from pathlib import Path
from typing import Any

from datasets import Dataset, concatenate_datasets, load_dataset

from .config import DataArguments, DatasetSpec

logger = logging.getLogger(__name__)

Message = dict[str, str]


def normalize_text(text: Any) -> str:
    """NFC-normalise Vietnamese text (mixed NFC/NFD diacritics are common in scraped data)."""
    if text is None:
        return ""
    return unicodedata.normalize("NFC", str(text)).strip()


# --------------------------------------------------------------------------------------------------
# Row formatters
# --------------------------------------------------------------------------------------------------


def from_messages(row: dict[str, Any]) -> list[Message]:
    return [{"role": m["role"], "content": normalize_text(m["content"])} for m in row["messages"]]


def _as_messages(value: Any, default_role: str) -> list[Message]:
    if isinstance(value, list):
        return [{"role": m["role"], "content": normalize_text(m["content"])} for m in value]
    return [{"role": default_role, "content": normalize_text(value)}]


def from_preference(row: dict[str, Any]) -> dict[str, list[Message]]:
    """``prompt`` / ``chosen`` / ``rejected`` as strings or as message lists."""
    prompt = _as_messages(row["prompt"], "user")
    chosen = _as_messages(row["chosen"], "assistant")
    rejected = _as_messages(row["rejected"], "assistant")
    # Some datasets store the full conversation in chosen/rejected: strip the shared prompt prefix.
    if len(chosen) > 1 and chosen[: len(prompt)] == prompt:
        chosen, rejected = chosen[len(prompt) :], rejected[len(prompt) :]
    return {"prompt": prompt, "chosen": chosen, "rejected": rejected}


# --------------------------------------------------------------------------------------------------
# Post-processing helpers
# --------------------------------------------------------------------------------------------------


def add_system_prompt(messages: list[Message], system_prompt: str | None) -> list[Message]:
    if not system_prompt or (messages and messages[0]["role"] == "system"):
        return messages
    return [{"role": "system", "content": system_prompt}, *messages]


def is_valid_conversation(messages: list[Message], min_response_chars: int) -> bool:
    non_system = [m for m in messages if m["role"] != "system"]
    if len(non_system) < 2 or non_system[-1]["role"] != "assistant":
        return False
    if any(m["role"] not in {"user", "assistant", "tool"} for m in non_system):
        return False
    return all(len(m["content"]) >= min_response_chars for m in non_system if m["role"] == "assistant")


def _fingerprint(example: dict[str, Any]) -> str:
    return hashlib.sha1(json.dumps(example, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def deduplicate(dataset: Dataset) -> Dataset:
    seen: set[str] = set()
    keep = []
    for i, ex in enumerate(dataset):
        fp = _fingerprint(ex)
        if fp not in seen:
            seen.add(fp)
            keep.append(i)
    if len(keep) < len(dataset):
        logger.info("Deduplication removed %d rows", len(dataset) - len(keep))
    return dataset.select(keep)


# --------------------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------------------


def check_local_file(spec: DatasetSpec) -> None:
    if not isinstance(spec.data_files, str) or "://" in spec.data_files:
        return
    if not Path(spec.data_files).exists():
        raise FileNotFoundError(f"{spec.data_files} does not exist. Create it first with `vietllm-prepare`.")


def load_raw(spec: DatasetSpec, seed: int) -> Dataset:
    check_local_file(spec)
    ds = load_dataset(spec.path, split=spec.split, data_files=spec.data_files)
    if spec.max_samples is not None and spec.max_samples < len(ds):
        ds = ds.shuffle(seed=seed).select(range(spec.max_samples))
    return ds


def format_sft_dataset(
    ds: Dataset, spec: DatasetSpec, data_args: DataArguments, num_proc: int | None
) -> Dataset:
    if "messages" not in ds.column_names:
        raise ValueError(f"SFT dataset {spec.data_files or spec.path} needs a 'messages' column")
    system_prompt = spec.system_prompt if spec.system_prompt is not None else data_args.system_prompt

    def _map(row: dict[str, Any]) -> dict[str, Any]:
        return {"messages": add_system_prompt(from_messages(row), system_prompt)}

    ds = ds.map(_map, remove_columns=ds.column_names, num_proc=num_proc, desc=f"format {spec.path}")
    return ds.filter(
        lambda r: is_valid_conversation(r["messages"], data_args.min_response_chars),
        num_proc=num_proc,
        desc="filter",
    )


def format_preference_dataset(
    ds: Dataset, spec: DatasetSpec, data_args: DataArguments, num_proc: int | None
) -> Dataset:
    if not {"prompt", "chosen", "rejected"} <= set(ds.column_names):
        raise ValueError(f"DPO dataset {spec.data_files or spec.path} needs prompt/chosen/rejected columns")
    system_prompt = spec.system_prompt if spec.system_prompt is not None else data_args.system_prompt

    def _map(row: dict[str, Any]) -> dict[str, Any]:
        out = from_preference(row)
        out["prompt"] = add_system_prompt(out["prompt"], system_prompt)
        return out

    ds = ds.map(_map, remove_columns=ds.column_names, num_proc=num_proc, desc=f"format {spec.path}")
    return ds.filter(
        lambda r: bool(r["chosen"]) and bool(r["rejected"]) and r["chosen"] != r["rejected"],
        num_proc=num_proc,
    )


def build_datasets(
    specs: list[DatasetSpec], data_args: DataArguments, seed: int, task: str = "sft"
) -> tuple[Dataset, Dataset | None]:
    """Load, format, concatenate, deduplicate and split. ``task`` is ``"sft"`` or ``"dpo"``."""
    if not specs:
        raise ValueError("No datasets configured: add a `datasets:` list to your YAML config.")
    num_proc = data_args.preprocessing_num_workers
    parts = []
    for spec in specs:
        raw = load_raw(spec, seed)
        if task == "sft":
            part = format_sft_dataset(raw, spec, data_args, num_proc)
        else:
            part = format_preference_dataset(raw, spec, data_args, num_proc)
        logger.info("Loaded %s: %d rows", spec.data_files or spec.path, len(part))
        parts.append(part)

    mixture = concatenate_datasets(parts).shuffle(seed=seed)
    if data_args.deduplicate:
        mixture = deduplicate(mixture)

    if data_args.eval_split_size <= 0 or len(mixture) < 10:
        return mixture, None
    test_size = max(1, int(len(mixture) * data_args.eval_split_size))
    if data_args.max_eval_samples is not None:
        test_size = min(test_size, data_args.max_eval_samples)
    split = mixture.train_test_split(test_size=test_size, seed=seed)
    logger.info("Train rows: %d | eval rows: %d", len(split["train"]), len(split["test"]))
    return split["train"], split["test"]
