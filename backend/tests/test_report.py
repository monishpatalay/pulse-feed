from pulse.eval.report import README_END, README_START, update_readme


def test_update_readme_replaces_only_the_marked_block(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text(f"intro\n{README_START}\nstale 0.99\n{README_END}\noutro\n")
    lt = {
        "config": {"concurrent_users": 4}, "hardware": {"cpu": "cpu"},
        "recommend_ms": {"p50": 1, "p95": 2, "p99": 3}, "recommend_rps": 9,
        "state_freshness_ms": None, "model_freshness": {"seconds": 5},
    }  # fmt: skip
    update_readme(readme, {"loadtest.json": lt})
    text = readme.read_text()
    assert text.startswith("intro\n") and text.endswith("\noutro\n")
    assert "stale" not in text and "1 / 2 / 3 ms at 9 req/s" in text
