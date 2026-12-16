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
