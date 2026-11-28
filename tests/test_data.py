import json
from pathlib import Path

import pytest
from datasets import Dataset

from vietllm.config import DataArguments, DatasetSpec
from vietllm.data import (
    add_system_prompt,
    build_datasets,
    deduplicate,
    from_messages,
    from_preference,
    is_valid_conversation,
    load_raw,
    normalize_text,
)

ROOT = Path(__file__).resolve().parents[1]


def test_normalize_text_nfc():
    nfd = "Việt Nam"  # decomposed "Việt"
    assert normalize_text(nfd) == "Việt Nam"


def test_preference_strips_shared_prompt():
    prompt = [{"role": "user", "content": "Q"}]
    row = {
        "prompt": prompt,
        "chosen": prompt + [{"role": "assistant", "content": "good"}],
        "rejected": prompt + [{"role": "assistant", "content": "bad"}],
    }
    out = from_preference(row)
    assert out["chosen"] == [{"role": "assistant", "content": "good"}]
    assert out["rejected"] == [{"role": "assistant", "content": "bad"}]
    out = from_preference({"prompt": "Q", "chosen": "good", "rejected": "bad"})
    assert out["prompt"] == prompt


def test_system_prompt_and_validation():
    msgs = [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "Answer"}]
    with_sys = add_system_prompt(msgs, "SYS")
    assert with_sys[0] == {"role": "system", "content": "SYS"}
    assert add_system_prompt(with_sys, "OTHER") == with_sys
    assert add_system_prompt(msgs, "") == msgs
    assert is_valid_conversation(with_sys, 2)
    assert not is_valid_conversation(msgs[:1], 2)  # no assistant
    assert not is_valid_conversation([msgs[0], {"role": "assistant", "content": "x"}], 2)  # too short


def test_deduplicate():
    ds = Dataset.from_list([{"a": 1}, {"a": 1}, {"a": 2}])
    assert len(deduplicate(ds)) == 2


def test_local_jsonl_spec_resolves_to_json_builder():
    spec = DatasetSpec(path=str(ROOT / "data/examples/sft_vi.jsonl"))
    assert spec.path == "json" and spec.data_files.endswith("sft_vi.jsonl")


def test_missing_local_file_explains_how_to_create_it():
    spec = DatasetSpec(path="outputs/data/does_not_exist.jsonl")
    with pytest.raises(FileNotFoundError, match="vietllm-prepare"):
        load_raw(spec, seed=0)


def test_messages_are_nfc_normalized():
    nfd = "Vi\u00ea\u0323t"
    row = {"messages": [{"role": "user", "content": nfd}]}
    assert from_messages(row)[0]["content"] == "Việt"


def test_build_sft_from_examples():
    specs = [DatasetSpec(path=str(ROOT / "data/examples/sft_vi.jsonl"))]
    train, test = build_datasets(specs, DataArguments(eval_split_size=0), seed=0, task="sft")
    assert test is None and len(train) == 8
    row = train[0]["messages"]
    assert row[0]["role"] == "system" and row[-1]["role"] == "assistant"
    # an explicit system prompt in the data is preserved
    all_rows = [r["messages"] for r in train]
    assert any(r[0]["content"] == "Bạn là trợ lí dịch thuật." for r in all_rows)


def test_build_dpo():
    specs = [DatasetSpec(path=str(ROOT / "data/examples/preference_vi.jsonl"))]
    train, _ = build_datasets(specs, DataArguments(eval_split_size=0), seed=0, task="dpo")
    assert set(train.column_names) == {"prompt", "chosen", "rejected"}
    assert train[0]["prompt"][0]["role"] == "system"


def test_eval_prompts_file_is_valid():
    with open(ROOT / "data/eval/prompts_vi.jsonl", encoding="utf-8") as fh:
        assert all("prompt" in json.loads(line) for line in fh)
