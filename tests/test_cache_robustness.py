"""Cache behaviour under concurrency, eviction, and corrupt state on disk."""

import json
import threading

import pytest

from tokenopt.cache import ResponseCache


def test_rejects_invalid_size():
    with pytest.raises(ValueError):
        ResponseCache(max_entries=0)


def test_lru_eviction_bounds_memory():
    cache = ResponseCache(max_entries=10)
    for i in range(50):
        cache.put(f"prompt {i}", f"response {i}")
    assert len(cache) == 10
    assert cache.stats.evictions == 40


def test_eviction_drops_least_recently_used():
    cache = ResponseCache(max_entries=3)
    cache.put("a", "1")
    cache.put("b", "2")
    cache.put("c", "3")
    cache.get("a")          # 'a' becomes most recently used
    cache.put("d", "4")     # evicts 'b'
    assert cache.get("a") == "1"
    assert cache.get("b") is None


def test_expired_entry_is_purged_not_just_hidden():
    cache = ResponseCache(ttl_seconds=0)
    cache.put("q", "a")
    assert cache.get("q") is None
    assert len(cache) == 0


def test_corrupt_json_file_does_not_prevent_startup(tmp_path):
    path = tmp_path / "cache.json"
    path.write_text("{ this is not json")
    cache = ResponseCache(path=path)
    assert len(cache) == 0
    cache.put("q", "a")  # still usable
    assert cache.get("q") == "a"


def test_non_dict_json_ignored(tmp_path):
    path = tmp_path / "cache.json"
    path.write_text("[1, 2, 3]")
    assert len(ResponseCache(path=path)) == 0


def test_malformed_rows_skipped_but_good_rows_loaded(tmp_path):
    path = tmp_path / "cache.json"
    good = ResponseCache(path=path)
    good.put("keep me", "value")
    data = json.loads(path.read_text())
    data["broken"] = {"response": "x"}          # missing token counts
    data["alsobroken"] = "not even a dict"
    path.write_text(json.dumps(data))

    reloaded = ResponseCache(path=path)
    assert reloaded.get("keep me") == "value"
    assert len(reloaded) == 1


def test_binary_garbage_file_ignored(tmp_path):
    path = tmp_path / "cache.json"
    path.write_bytes(b"\xff\xfe\x00\x01binary")
    assert len(ResponseCache(path=path)) == 0


def test_persist_is_atomic_leaving_no_partial_file(tmp_path):
    path = tmp_path / "nested" / "cache.json"
    cache = ResponseCache(path=path)
    cache.put("q", "a")
    assert path.exists()
    assert not list(path.parent.glob("*.tmp"))
    assert json.loads(path.read_text())


def test_clear_empties_cache():
    cache = ResponseCache()
    cache.put("q", "a")
    cache.clear()
    assert len(cache) == 0


def test_concurrent_writes_do_not_corrupt_state():
    cache = ResponseCache(max_entries=1000)
    barrier = threading.Barrier(16)

    def worker(n):
        barrier.wait()
        for i in range(50):
            cache.put(f"t{n}-{i}", f"r{n}-{i}")

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(cache) == 800
    assert cache.get("t3-7") == "r3-7"


def test_concurrent_reads_keep_statistics_consistent():
    """Unsynchronised counters lose increments under contention."""
    cache = ResponseCache()
    cache.put("shared", "value")
    barrier = threading.Barrier(20)

    def worker():
        barrier.wait()
        for _ in range(100):
            cache.get("shared")

    threads = [threading.Thread(target=worker) for _ in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert cache.stats.hits == 2000
    assert cache.stats.hit_rate == 1.0


def test_concurrent_eviction_stays_within_bound():
    cache = ResponseCache(max_entries=25)
    barrier = threading.Barrier(8)

    def worker(n):
        barrier.wait()
        for i in range(100):
            cache.put(f"{n}-{i}", "x")

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(cache) == 25


def test_unicode_keys_and_values_roundtrip(tmp_path):
    path = tmp_path / "cache.json"
    cache = ResponseCache(path=path)
    cache.put("你好 \U0001f600", "réponse")
    assert ResponseCache(path=path).get("你好 \U0001f600") == "réponse"


def test_very_long_prompt_key_is_bounded():
    """Keys are hashed, so a megabyte prompt costs a fixed-size key."""
    cache = ResponseCache()
    cache.put("x" * 1_000_000, "ok")
    assert cache.get("x" * 1_000_000) == "ok"
