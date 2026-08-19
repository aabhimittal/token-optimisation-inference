import subprocess
import sys


def run_cli(args, input_text=None):
    return subprocess.run(
        [sys.executable, "-m", "tokenopt.cli", *args],
        input=input_text,
        capture_output=True,
        text=True,
    )


def test_count_stdin():
    result = run_cli(["count", "-"], input_text="hello world")
    assert result.returncode == 0
    assert int(result.stdout.strip()) >= 1


def test_compress_stdin():
    result = run_cli(
        ["compress", "-", "--level", "medium"],
        input_text="Could you please   summarize   this text.",
    )
    assert result.returncode == 0
    assert "could you please" not in result.stdout.lower()
    assert "tokens" in result.stderr


def test_estimate_all_models():
    result = run_cli(["estimate", "-"], input_text="hello")
    assert result.returncode == 0
    assert "claude-sonnet-4-5" in result.stdout


def test_route():
    result = run_cli(["route", "-"], input_text="Classify this as spam or ham.")
    assert result.returncode == 0
    assert "model:" in result.stdout


def test_pack(tmp_path):
    doc = tmp_path / "doc.txt"
    doc.write_text(
        "Rotating keys is done in Settings.\n\nThe cafeteria serves pizza."
    )
    result = run_cli(
        ["pack", str(doc), "--query", "rotate keys", "--budget", "15"]
    )
    assert result.returncode == 0
    assert "Rotating keys" in result.stdout


def test_optimize_pipeline():
    result = run_cli(
        ["optimize", "-"],
        input_text="Please kindly extract the names from this list.",
    )
    assert result.returncode == 0
    assert "routed to:" in result.stderr


def test_verify_reports_safe_compression():
    result = run_cli(
        ["verify", "-"],
        input_text="Please note that you must retry 3 times. Do not exceed 15%.",
    )
    assert result.returncode == 0
    assert "safe:" in result.stderr
    assert "3" in result.stdout and "15%" in result.stdout


def test_dedupe_removes_repeated_passage(tmp_path):
    passage = "The API key is rotated every ninety days by an administrator."
    doc = tmp_path / "doc.txt"
    doc.write_text(f"{passage}\n\nUnrelated filler content here.\n\n{passage}")
    result = run_cli(["dedupe", str(doc)])
    assert result.returncode == 0
    assert result.stdout.count("rotated every ninety days") == 1


def test_prefix_reports_cache_economics(tmp_path):
    static = tmp_path / "sys.txt"
    static.write_text("You are a careful support agent. Follow policy. " * 300)
    result = run_cli(
        ["prefix", "-", "--static", str(static), "--calls", "200"],
        input_text="What is the refund window?",
    )
    assert result.returncode == 0
    assert "cacheable prefix" in result.stderr
    assert "break-even" in result.stderr


def test_prefix_warns_on_short_static_prompt(tmp_path):
    static = tmp_path / "sys.txt"
    static.write_text("Be helpful.")
    result = run_cli(
        ["prefix", "-", "--static", str(static)], input_text="Hi"
    )
    assert result.returncode == 0
    assert "no cacheable prefix" in result.stderr
