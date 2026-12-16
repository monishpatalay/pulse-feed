"""Load test + end-to-end freshness for the API (PRD §8: p95 /recommend < 50 ms).

    make loadtest            # or: cd backend && uv run python ../scripts/loadtest.py

Starts its own uvicorn (1 worker, in-memory bus, online trainer ON) on a copy of the artifacts,
drives it with N concurrent simulated users (recommend -> watch -> events), then measures:
  * client-side latency p50/p95/p99 and throughput for /recommend and /events,
  * state freshness: time from a long-view event to a card saying "...you watched fully",
  * model freshness: time from events to the next hot-swapped online model version.
Writes reports/loadtest.json.
"""

import argparse
import asyncio
import json
import os
import platform
import random
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PORT = 8077
BASE = f"http://127.0.0.1:{PORT}"


def pct(xs: list[float]) -> dict:
    a = np.asarray(xs)
    return {
        "n": len(a),
        **{f"p{q}": round(float(np.percentile(a, q)), 2) for q in (50, 95, 99)},
        "max": round(float(a.max()), 2),
    }


def hardware() -> dict:
    chip = platform.processor()
    if sys.platform == "darwin":
        chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                              capture_output=True, text=True).stdout.strip() or chip  # fmt: skip
    return {"platform": platform.platform(), "machine": platform.machine(), "cpu": chip,
            "logical_cpus": os.cpu_count(), "python": platform.python_version()}  # fmt: skip


def start_server(artifacts: Path) -> subprocess.Popen:
    env = os.environ | {
        "PULSE_ARTIFACTS_DIR": str(artifacts), "PULSE_RUN_TRAINER": "true",
        "PULSE_BUS_URL": "memory://", "PULSE_REDIS_URL": "memory://",
        # all simulated users share one IP; abuse limits would measure 429s, not the API
        "PULSE_RATE_LIMIT_PER_MIN": "0", "PULSE_SESSION_LIMIT_PER_MIN": "0",
        "PULSE_SESSION_LIMIT_GLOBAL_PER_MIN": "0",
    }  # fmt: skip
    cmd = [sys.executable, "-m", "uvicorn", "pulse.serving.app:app", "--port", str(PORT),
           "--log-level", "warning"]  # fmt: skip
    return subprocess.Popen(cmd, cwd=ROOT / "backend", env=env)


async def wait_ready(client: httpx.AsyncClient, timeout_s: float = 60) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            if (await client.get("/healthz")).status_code == 200:
                return
        except httpx.TransportError:
            pass
        await asyncio.sleep(0.25)
    raise RuntimeError("server did not become ready")


async def new_session(client: httpx.AsyncClient, persona: int | None) -> str:
    r = await client.post("/session", json={"persona_user_id": persona})
    r.raise_for_status()
    return r.json()["session_id"]


async def user_loop(client, sid, until, lat_rec, lat_ev, errors, rng) -> None:
    while time.time() < until:
        t0 = time.perf_counter()
        r = await client.get("/recommend", params={"session_id": sid, "k": 10})
        lat_rec.append((time.perf_counter() - t0) * 1000)
        if r.status_code != 200:
            errors.append(r.status_code)
            continue
        cards = r.json()
        now = int(time.time() * 1000)
        events = []
        for c in cards[: rng.randint(2, 5)]:  # a user swipes through a few cards per fetch
            watch = rng.choice([400, 900, 2500, 6000, 15000])
            events.append({"session_id": sid, "video_id": c["video_id"], "type": "view",
                           "watch_ms": watch, "ts": now})  # fmt: skip
            if watch >= 6000 and rng.random() < 0.2:
                events.append({"session_id": sid, "video_id": c["video_id"], "type": "like",
                               "ts": now})  # fmt: skip
        t0 = time.perf_counter()
        r = await client.post("/events", json={"events": events})
        lat_ev.append((time.perf_counter() - t0) * 1000)
        if r.status_code != 202:
            errors.append(r.status_code)
        await asyncio.sleep(rng.uniform(0.05, 0.2))  # think time


async def state_freshness(client: httpx.AsyncClient, trials: int) -> list[float]:
    """ms from POST of one long view until a /recommend card cites a fully watched video."""
    out = []
    for _ in range(trials):
        sid = await new_session(client, None)
        first = (await client.get("/recommend", params={"session_id": sid, "k": 10})).json()
        ev = {"session_id": sid, "video_id": first[0]["video_id"], "type": "view",
              "watch_ms": 30_000, "ts": int(time.time() * 1000)}  # fmt: skip
        t0 = time.perf_counter()
        await client.post("/events", json={"events": [ev]})
        while time.perf_counter() - t0 < 10:
            recs = (await client.get("/recommend", params={"session_id": sid, "k": 10})).json()
            if any("watched fully" in c["reason"] for c in recs):
                out.append((time.perf_counter() - t0) * 1000)
                break
            await asyncio.sleep(0.005)
    return out


async def model_freshness(client: httpx.AsyncClient, timeout_s: float) -> dict:
    """Seconds from now (traffic already flowing) until the served model version changes."""
    v0 = (await client.get("/metrics")).json()["model_version"]
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        m = (await client.get("/metrics")).json()
        if m["model_version"] != v0:
            return {"from_version": v0, "to_version": m["model_version"],
                    "seconds": round(time.time() - t0, 2), "trainer": m["trainer"]}  # fmt: skip
        await asyncio.sleep(0.1)
    return {"from_version": v0, "to_version": None, "seconds": None}


async def main_async(args) -> dict:
    rng = random.Random(0)
    limits = httpx.Limits(max_connections=args.users * 2)
    async with httpx.AsyncClient(base_url=BASE, timeout=10, limits=limits) as client:
        await wait_ready(client)
        personas = [p["user_id"] for p in (await client.get("/personas")).json()]
        sids = [await new_session(client, rng.choice(personas + [None])) for _ in range(args.users)]
        lat_rec, lat_ev, errors = [], [], []
        # warm-up (first FAISS/LightGBM calls, allocator) is excluded from the numbers
        warm_until = time.time() + args.warmup
        await asyncio.gather(*(user_loop(client, s, warm_until, [], [], [], rng) for s in sids))
        t0 = time.time()
        until = t0 + args.duration
        load = asyncio.gather(
            *(user_loop(client, s, until, lat_rec, lat_ev, errors, rng) for s in sids)
        )
        model = await model_freshness(client, args.duration)
        await load
        wall = time.time() - t0
        server = (await client.get("/metrics")).json()
        fresh = await state_freshness(client, args.freshness_trials)
    return {
        "config": {
            "concurrent_users": args.users,
            "duration_s": args.duration,
            "warmup_s": args.warmup,
            "workers": 1,
            "bus": "memory",
            "state": "fakeredis",
            "online_trainer": True,
        },  # fmt: skip
        "hardware": hardware(),
        "recommend_ms": pct(lat_rec),
        "events_ms": pct(lat_ev),
        "recommend_rps": round(len(lat_rec) / wall, 1),
        "events_requests_per_s": round(len(lat_ev) / wall, 1),
        "errors": len(errors),
        "server_side_recommend_ms": server["recommend_latency_ms"],
        "server_events_total": server["events_total"],
        "server_events_dropped": server["events_dropped"],
        "cache_hit_rate": server["cache_hit_rate"],
        "state_freshness_ms": pct(fresh) if fresh else None,
        "state_freshness_success": f"{len(fresh)}/{args.freshness_trials}",
        "model_freshness": model,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", type=int, default=32)
    ap.add_argument("--duration", type=float, default=60)
    ap.add_argument("--warmup", type=float, default=5)
    ap.add_argument("--freshness-trials", type=int, default=20)
    ap.add_argument("--artifacts", type=Path, default=ROOT / "data" / "artifacts")
    ap.add_argument("--out", type=Path, default=ROOT / "reports" / "loadtest.json")
    args = ap.parse_args()
    tmp = Path(tempfile.mkdtemp(prefix="pulse-loadtest-"))
    # a private copy: the online trainer publishes versions there, not into data/artifacts
    shutil.copytree(args.artifacts, tmp / "artifacts", ignore=shutil.ignore_patterns("versions"))
    server = start_server(tmp / "artifacts")
    try:
        result = asyncio.run(main_async(args))
    finally:
        server.terminate()
        server.wait(timeout=10)
        shutil.rmtree(tmp, ignore_errors=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    from pulse.eval.report import write_results_md  # backend venv (make loadtest)

    write_results_md(args.out.parent)
    keys = ("recommend_ms", "events_ms", "recommend_rps", "state_freshness_ms", "model_freshness")
    print(json.dumps({k: result[k] for k in keys}, indent=1))


if __name__ == "__main__":
    main()
