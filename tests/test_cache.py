from tokenopt.cache import ResponseCache, normalize_prompt


def test_miss_then_hit():
    cache = ResponseCache()
    assert cache.get("What is 2+2?") is None
    cache.put("What is 2+2?", "4")
    assert cache.get("What is 2+2?") == "4"
    assert cache.stats.hits == 1
    assert cache.stats.misses == 1


def test_normalised_variants_hit():
    cache = ResponseCache()
    cache.put("What is the capital of France?", "Paris")
    assert cache.get("  what is the capital of france  ") == "Paris"
    assert cache.get("WHAT IS THE CAPITAL OF FRANCE?!") == "Paris"


def test_savings_accumulate():
    cache = ResponseCache(model="claude-sonnet-4-5")
    cache.put("long prompt " * 50, "long answer " * 50)
    cache.get("long prompt " * 50)
    cache.get("long prompt " * 50)
    assert cache.stats.tokens_saved > 0
    assert cache.stats.cost_saved_usd > 0
    assert cache.stats.hit_rate == 1.0


def test_ttl_expiry():
    cache = ResponseCache(ttl_seconds=0)
    cache.put("q", "a")
    assert cache.get("q") is None  # instantly expired


def test_persistence_roundtrip(tmp_path):
    path = tmp_path / "cache.json"
    c1 = ResponseCache(path=path)
    c1.put("q1", "a1")
    c2 = ResponseCache(path=path)
    assert c2.get("q1") == "a1"


def test_corrupt_cache_file_ignored(tmp_path):
    path = tmp_path / "cache.json"
    path.write_text("{not valid json")
    cache = ResponseCache(path=path)
    assert len(cache) == 0


def test_normalize_prompt():
    assert normalize_prompt("  Hello   World?  ") == "hello world"
