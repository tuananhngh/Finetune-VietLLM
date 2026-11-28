from vietllm.drift import count_usable_prompts, find_chinese, score_answer


def test_clean_vietnamese_has_no_chinese():
    text = "Hà Nội là thủ đô của Việt Nam. Hiện tượng El Niño làm nước biển ấm lên, which is bad."
    assert find_chinese(text) == []


def test_chinese_words_are_found():
    matches = find_chinese("Sản phẩm sẽ được推出 trong thời gian tới, biết汇率 là 25.000.")
    assert [match.group() for match in matches] == ["推出", "汇率"]


def test_other_scripts_are_not_flagged():
    assert find_chinese("Góc α và β, tiếng Nhật ひらがな, tiếng Hàn 한국어, tiếng Nga Привет.") == []


def test_score_answer_keeps_messages_and_snippet():
    messages = [{"role": "user", "content": "p"}]
    answer = {"response": "Nước biển 海水 ấm lên.", "finish_reason": "stop"}
    row = score_answer({"prompt": "p"}, messages, 0, answer)
    assert row["drift"] and row["messages"] == messages and row["finish_reason"] == "stop"
    assert row["chinese_words"] == ["海水"]
    assert "海水" in row["snippets"][0]


def test_count_usable_prompts_needs_clean_and_drifted_answers():
    rows = [
        {"prompt": "a", "drift": True},
        {"prompt": "a", "drift": False},
        {"prompt": "b", "drift": True},
        {"prompt": "c", "drift": False},
    ]
    assert count_usable_prompts(rows) == 1
