from tokenopt.tokenizer import count_tokens, heuristic_count


def test_empty():
    assert count_tokens("") == 0
    assert heuristic_count("") == 0


def test_monotonic_with_length():
    short = heuristic_count("hello world")
    long = heuristic_count("hello world " * 50)
    assert long > short


def test_prose_estimate_in_sane_range():
    # ~120 words of prose should land in a plausible token range.
    text = ("the quick brown fox jumps over the lazy dog " * 15).strip()
    n = heuristic_count(text)
    words = len(text.split())
    assert 0.8 * words <= n <= 2.0 * words


def test_punctuation_costs_tokens():
    assert heuristic_count("a,b,c,d,e") > heuristic_count("abcde")


def test_count_tokens_never_zero_for_content():
    assert count_tokens("x") >= 1
