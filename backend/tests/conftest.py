import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from pulse.config import Settings
from pulse.data.load import RawData, load_raw

FIXTURE = Path(__file__).parent / "fixtures" / "kuairand"


@pytest.fixture(scope="session")
def raw() -> RawData:
    return load_raw(FIXTURE)


@pytest.fixture
def cfg(tmp_path: Path) -> Settings:
    return Settings(
        raw_dir=FIXTURE,
        artifacts_dir=tmp_path / "artifacts",
        reports_dir=tmp_path / "reports",
        epochs=2,
        batch_size=256,
        bootstrap_samples=5,
    )


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory) -> Path:
    """Models trained on the fixture, once per test module (a module may publish versions)."""
    out = tmp_path_factory.mktemp("artifacts")
    env = {**os.environ, "PULSE_RAW_DIR": str(FIXTURE), "PULSE_ARTIFACTS_DIR": str(out),
           "PULSE_EPOCHS": "2", "PULSE_BATCH_SIZE": "256"}  # fmt: skip
    subprocess.run([sys.executable, "-m", "pulse.train"], env=env, check=True, capture_output=True)
    return out


@pytest.fixture
def client(artifacts, monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.setenv("PULSE_ARTIFACTS_DIR", str(artifacts))
    monkeypatch.setenv("PULSE_MODEL_POLL_S", "0.05")
    from pulse.serving.app import app

    with TestClient(app) as c:
        yield c


def wait_for(cond, timeout: float = 3.0) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.05)
    return False
