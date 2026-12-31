"""Single source of configuration. Override any field with a PULSE_<NAME> env var."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="PULSE_", env_file=ROOT / ".env", extra="ignore")

    raw_dir: Path = ROOT / "data/raw/KuaiRand-Pure/data"
    artifacts_dir: Path = ROOT / "data/artifacts"
    reports_dir: Path = ROOT / "reports"
    seed: int = 42

    # Splits (YYYYMMDD, inclusive). Two-tower trains on dates <= tower_end_date; the ranker
    # trains on the remaining days of the train log so the tower score it sees is out-of-sample.
    tower_end_date: int = 20220418

    # Two-tower
    emb_dim: int = 64
    history_len: int = 50
    max_tags: int = 3
    epochs: int = 3
    batch_size: int = 2048
    lr: float = 3e-3
    temperature: float = 0.05
    user_id_dropout: float = 0.2  # teaches the tower to serve anonymous sessions from history
    n_candidates: int = 300

    # Ranker blend: final = w * P(click) + (1 - w) * P(long_view)
    blend_click: float = 0.6
    bootstrap_samples: int = 200

    # Serving / streaming
    redis_url: str = "memory://"  # or redis://localhost:6379/0
    bus_url: str = "memory://"  # or kafka://localhost:19092
    run_consumer: bool = True  # fold events into user state inside the API process
    replay_speed: float = 0.0  # >0: replay the held-out log in-process (hosted demo traffic)
    run_trainer: bool = False  # online trainer inside the API process (hosted demo)
    model_poll_s: float = 1.0
    cors_origins: list[str] = ["*"]
    max_events_per_request: int = 100
    # Public-demo abuse limits, per client IP per minute (0 = off). /recommend and /events share
    # one budget; the app makes about 5 calls per card, so 600 is a swipe every half second.
    rate_limit_per_min: int = 600
    session_limit_per_min: int = 20
    # Caps live sessions at session_limit_global_per_min * session_ttl_s / 60 (7,200 by default).
    session_limit_global_per_min: int = 60
    session_ttl_s: int = 7_200  # idle sessions expire after this
    sweep_interval_s: float = 60.0  # how often expired sessions are freed (in-memory store)
    # Proxies in front of the API that append to X-Forwarded-For (HF Spaces: 1). 0 = use the
    # socket peer; never trust more hops than really exist, or clients can pick their own IP.
    proxy_hops: int = 0
    # λ for the live tag share at serving time. Training picks λ on held-out users (0.1 today).
    # 0.4 scores NDCG@10 0.4334 vs 0.4362 there (inside the ±0.003 CI) and is what lets a one-like
    # session keep a small tag at the top of the feed (DEVLOG "Small tags and skips").
    # None = use the trained value.
    serve_affinity_weight: float | None = 0.4

    # Online learning (PRD §6.3)
    online_interval_s: float = 10.0
    online_lr: float = 0.01
    online_steps: int = 3  # passes over each interval's buffered positives
    online_sparse_only: bool = True
    expiry_days: float = 7.0


def get_settings() -> Settings:
    return Settings()
