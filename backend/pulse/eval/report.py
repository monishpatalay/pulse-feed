"""Render reports/results.md from whatever reports/*.json exist. No numbers are typed by hand."""

import json
from pathlib import Path


def _ci(m: dict, digits: int = 4) -> str:
    return f"{m['value']:.{digits}f} [{m['ci_low']:.{digits}f}, {m['ci_high']:.{digits}f}]"


def _retrieval(r: dict) -> list[str]:
    lines = [
        "## Retrieval (random-exposure log)",
        "",
        f"{r['n_users']} users with ≥1 positive; {r['n_items']} items; user state as of "
        f"{r['user_state_as_of']}. 95% CI from {r['bootstrap_samples']} user-level bootstrap "
        "resamples.",
        "",
        "| Model | " + " | ".join(r["metrics"]) + " |",
        "|---|" + "---|" * len(r["metrics"]),
    ]
    for model in ("two_tower", "popularity"):
        lines.append(
            f"| {model} | " + " | ".join(_ci(m[model]) for m in r["metrics"].values()) + " |"
        )
    lines.append(
        "| random (expected) | "
        + " | ".join(f"{m['random_expected']:.4f}" for m in r["metrics"].values())
        + " |"
    )
    return lines


def _ranking(r: dict) -> list[str]:
    cols = [
        "auc_click", "gauc_click", "auc_long_view", "logloss_click", "logloss_long_view", "ndcg@10",
    ]  # fmt: skip
    lines = [
        "## Ranking (random-exposure log)",
        "",
        f"{r['n_rows']:,} rows. Base rates: click {r['base_rate']['click']:.3f}, long_view "
        f"{r['base_rate']['long_view']:.3f}. NDCG relevance: {r['ndcg_relevance']}. "
        "GAUC = per-user click AUC weighted by rows, ranked by each model's feed score. "
        f"Serving ranker: `{r.get('serving_ranker', 'n/a')}` ({r.get('selection', '')}).",
        "",
        "| Model | " + " | ".join(cols) + " |",
        "|---|" + "---|" * len(cols),
    ]
    for name, m in r["models"].items():
        lines.append(
            f"| {name} | " + " | ".join(_ci(m[c]) if c in m else "n/a" for c in cols) + " |"
        )
    preds = [f"{n}: click {m['mean_pred_click']:.3f}, long_view {m['mean_pred_long_view']:.3f}"
             for n, m in r["models"].items() if "mean_pred_click" in m]  # fmt: skip
    lines += ["", "Mean predicted probability (calibration check): " + "; ".join(preds) + "."]
    return lines


def _verdict(d: dict) -> str:
    if d["ci_low"] > 0:
        return "better"
    return "worse" if d["ci_high"] < 0 else "no significant difference"


def _freshness(f: dict) -> list[str]:
    cols = [("test", "gauc_click"), ("test", "ndcg@10"), ("test", "auc_click"),
            ("replay_prequential", "auc_click")]  # fmt: skip
    lines = [
        "## Freshness: static vs daily retrain vs online updates",
        "",
        f"{f['description']} Test = {f['test_rows']:,} random-exposure rows; replay = "
        f"{f['replay_rows']:,} standard-log rows scored before being trained on (prequential).",
        "",
        "| Arm | " + " | ".join(f"{s} {m}" for s, m in cols) + " | notes |",
        "|---|" + "---|" * (len(cols) + 1),
    ]
    for name, a in f["arms"].items():
        info = ", ".join(f"{k}={v}" for k, v in a["info"].items())
        lines.append(f"| {name} | " + " | ".join(_ci(a[s][m]) for s, m in cols) + f" | {info} |")
    lines += [
        "",
        "Paired differences on the same test users (95% CI):",
        "",
        "| Comparison | Δ GAUC | Δ NDCG@10 | Δ AUC | GAUC verdict |",
        "|---|---|---|---|---|",
    ]
    for k, d in f["paired_deltas_test"].items():
        lines.append(
            f"| {k} | {_ci(d['gauc_click'])} | {_ci(d['ndcg@10'])} | {_ci(d['auc_click'])} | "
            f"{_verdict(d['gauc_click'])} |"
        )
    lines += ["", "![per-day AUC](freshness.png)"]
    return lines


def _loadtest(r: dict) -> list[str]:
    c, h = r["config"], r["hardware"]
    pct = lambda m: f"{m['p50']} / {m['p95']} / {m['p99']}"  # noqa: E731
    fresh = r["state_freshness_ms"]
    mf = r["model_freshness"]
    return [
        "## Serving load test",
        "",
        f"{c['concurrent_users']} concurrent simulated users, {c['duration_s']}s, "
        f"1 uvicorn worker, {c['bus']} bus, online trainer on. "
        f"{h['cpu']} ({h['logical_cpus']} logical CPUs), "
        f"{h['platform']}.",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| /recommend p50 / p95 / p99 (ms, client) | {pct(r['recommend_ms'])} |",
        f"| /events p50 / p95 / p99 (ms, client) | {pct(r['events_ms'])} |",
        f"| /recommend throughput (req/s) | {r['recommend_rps']} |",
        f"| errors | {r['errors']} |",
        f"| long view -> feed cites it (ms, p50 / p95) | "
        f"{f'{fresh["p50"]} / {fresh["p95"]}' if fresh else 'n/a'} "
        f"({r['state_freshness_success']} trials) |",
        f"| events -> next hot-swapped model (s) | {mf['seconds']} |",
    ]


RENDERERS = {
    "retrieval.json": _retrieval,
    "ranking.json": _ranking,
    "freshness.json": _freshness,
    "loadtest.json": _loadtest,
}


README_START, README_END = "<!-- results:start -->", "<!-- results:end -->"


def _headline(rep: dict[str, dict]) -> list[str]:
    """The README's results table: a few numbers, each copied from reports/*.json."""
    rows = ["| What | Result |", "|---|---|"]
    if r := rep.get("retrieval.json"):
        m = r["metrics"]["recall@300"]
        rows.append(
            f"| Recall@300, two-tower vs popularity vs random | {_ci(m['two_tower'], 3)} vs "
            f"{_ci(m['popularity'], 3)} vs {m['random_expected']:.3f} |"
        )
    if r := rep.get("ranking.json"):
        ms = r["models"]
        serving = next(k for k in ms if k.startswith("tower_affinity"))
        for metric in ("gauc_click", "ndcg@10"):
            rows.append(
                f"| {metric}: serving ranker `{serving}` vs LightGBM blend vs popularity | "
                f"{_ci(ms[serving][metric], 3)} vs {_ci(ms['lgbm_binary_blend'][metric], 3)} vs "
                f"{_ci(ms['popularity'][metric], 3)} |"
            )
    if f := rep.get("freshness.json"):
        for k, d in f["paired_deltas_test"].items():
            rows.append(
                f"| Δ GAUC on unbiased test, {k} | {_ci(d['gauc_click'])} "
                f"({_verdict(d['gauc_click'])}) |"
            )
        a = f["arms"]
        rows.append(
            "| Prequential AUC on the replayed log: online (hourly) vs daily vs static | "
            + " vs ".join(
                _ci(a[n]["replay_prequential"]["auc_click"], 3)
                for n in ("C_online_sparse_60min", "B_daily_retrain", "A_static")
            )
            + " |"
        )
    if lt := rep.get("loadtest.json"):
        rows += [
            f"| /recommend p50 / p95 / p99, {lt['config']['concurrent_users']} users, "
            f"{lt['hardware']['cpu']} | {lt['recommend_ms']['p50']} / {lt['recommend_ms']['p95']}"
            f" / {lt['recommend_ms']['p99']} ms at {lt['recommend_rps']} req/s |",
            f"| Event POSTed -> feed cites it (p50) | {lt['state_freshness_ms']['p50']} ms |"
            if lt["state_freshness_ms"]
            else "| Event POSTed -> feed cites it | n/a |",
            f"| Events -> next online model live | {lt['model_freshness']['seconds']} s |",
        ]
    return rows


def update_readme(readme: Path, rep: dict[str, dict]) -> None:
    if not readme.exists():
        return
    text = readme.read_text()
    start, end = text.find(README_START), text.find(README_END)
    if start < 0 or end < start:
        return
    block = "\n".join([README_START, *_headline(rep), README_END])
    readme.write_text(text[:start] + block + text[end + len(README_END) :])


def write_results_md(reports_dir: Path) -> None:
    out = [
        "# Results",
        "",
        "_Generated from `reports/*.json` (`make eval`, `make freshness`, `make loadtest`). "
        "Do not edit._",
        "",
    ]
    rep = {
        f: json.loads((reports_dir / f).read_text())
        for f in RENDERERS
        if (reports_dir / f).exists()
    }
    for fname, data in rep.items():
        out += RENDERERS[fname](data) + [""]
    (reports_dir / "results.md").write_text("\n".join(out))
    update_readme(reports_dir.parent / "README.md", rep)


if __name__ == "__main__":
    from pulse.config import get_settings

    write_results_md(get_settings().reports_dir)
