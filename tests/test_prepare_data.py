from vietllm.prepare_data import from_alpaca, make_pairs

MESSAGES = [{"role": "system", "content": "S"}, {"role": "user", "content": "Q"}]
CLEAN = "Câu trả lời đầy đủ bằng tiếng Việt."


def drift_row(response, drift, finish_reason="stop", messages=MESSAGES):
    return {"messages": messages, "response": response, "drift": drift, "finish_reason": finish_reason}


def test_alpaca_with_and_without_input():
    msgs = from_alpaca({"instruction": "Dịch", "input": "hello", "output": "xin chào"})
    assert msgs == [
        {"role": "user", "content": "Dịch\n\nhello"},
        {"role": "assistant", "content": "xin chào"},
    ]
    assert from_alpaca({"instruction": "Chào", "input": "", "output": "Xin chào"})[0]["content"] == "Chào"


def test_make_pairs_uses_sent_messages_as_prompt():
    rows = [drift_row("Có 海水", True), drift_row(CLEAN, False)]
    assert make_pairs(rows, min_chars=5) == [{"prompt": MESSAGES, "chosen": CLEAN, "rejected": "Có 海水"}]


def test_make_pairs_skips_cut_off_or_short_chosen():
    rows = [
        drift_row("Có 海水", True),
        drift_row(CLEAN, False, finish_reason="length"),
        drift_row("", False),
    ]
    assert make_pairs(rows, min_chars=5) == []


def test_make_pairs_needs_both_kinds_per_prompt():
    other = [{"role": "user", "content": "Other"}]
    rows = [drift_row("Có 海水", True), drift_row(CLEAN, False, messages=other)]
    assert make_pairs(rows, min_chars=5) == []
