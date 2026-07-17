from tokenopt.compress import (
    CompressionLevel,
    compress,
    minify_json_blocks,
    normalize_whitespace,
    strip_code_comments,
)


def test_whitespace_normalisation():
    result = compress("hello    world\n\n\n\nbye  ", level=CompressionLevel.LIGHT)
    assert result.compressed == "hello world\n\nbye"
    assert result.tokens_saved >= 0


def test_dedupe_lines():
    text = "Rule: be terse.\nRule: be terse.\nRule: be kind."
    result = compress(text, level=CompressionLevel.LIGHT)
    assert result.compressed.count("be terse") == 1
    assert "be kind" in result.compressed


def test_json_minified_only_in_json_fences():
    text = '```json\n{\n  "a": 1,\n  "b": [1, 2]\n}\n```'
    out = minify_json_blocks(text)
    assert '{"a":1,"b":[1,2]}' in out


def test_invalid_json_untouched():
    text = "```json\n{not json}\n```"
    assert minify_json_blocks(text) == text


def test_filler_removed_at_medium():
    text = "Could you please summarize this in order to help me?"
    result = compress(text, level=CompressionLevel.MEDIUM)
    assert "could you please" not in result.compressed.lower()
    assert "in order to" not in result.compressed.lower()
    assert "summarize" in result.compressed.lower()


def test_light_does_not_strip_filler():
    text = "Could you please summarize this."
    result = compress(text, level=CompressionLevel.LIGHT)
    assert "Could you please" in result.compressed


def test_code_blocks_protected_from_prose_transforms():
    code = "```python\nx = 1    # in order to test\n```"
    result = compress("please note that this matters\n" + code,
                      level=CompressionLevel.MEDIUM)
    # Prose filler removed, code untouched (including its inline comment).
    assert "please note that" not in result.compressed.lower()
    assert "# in order to test" in result.compressed


def test_aggressive_strips_full_line_comments_keeps_inline():
    code = "```python\n# setup\nx = 1  # keep me\n```"
    out = strip_code_comments(code)
    assert "# setup" not in out
    assert "# keep me" in out


def test_shebang_preserved():
    code = "```bash\n#!/bin/bash\n# a comment\necho hi\n```"
    out = strip_code_comments(code)
    assert "#!/bin/bash" in out
    assert "# a comment" not in out


def test_applied_lists_only_effective_passes():
    result = compress("plain text", level=CompressionLevel.AGGRESSIVE)
    assert result.applied == []
    assert result.compressed == "plain text"


def test_ratio_bounds():
    result = compress("Kindly please note that basically this is a test.",
                      level=CompressionLevel.MEDIUM)
    assert 0 < result.ratio <= 1.0
