"""Versioned model files with an atomic LATEST pointer (shared by the trainer and the API).

Version 0 is the offline model (artifacts/tower.npz). The online trainer writes
versions/tower_v{n}.npz, then os.replace()s versions/LATEST, which is atomic on POSIX: a reader
sees either the old pointer or the new one, never a half-written file. Only the newest
KEEP_VERSIONS files are kept: each is ~9 MB and a busy trainer publishes every ~10 s.
"""

import json
import os
import time
from pathlib import Path

from pulse.models.tower_np import NumpyTower

# ponytail: count-based. A reader that read LATEST loads its file within one poll; 5 versions is
# ~50 s of margin at one publish per 10 s.
KEEP_VERSIONS = 5


def versions_dir(artifacts_dir: Path) -> Path:
    return artifacts_dir / "versions"


def read_latest(artifacts_dir: Path) -> dict | None:
    path = versions_dir(artifacts_dir) / "LATEST"
    return json.loads(path.read_text()) if path.exists() else None


def publish_version(artifacts_dir: Path, tower: NumpyTower, meta: dict) -> int:
    vdir = versions_dir(artifacts_dir)
    vdir.mkdir(parents=True, exist_ok=True)
    latest = read_latest(artifacts_dir)
    version = (latest["version"] if latest else 0) + 1
    tower = NumpyTower(**{**tower.__dict__, "version": version})
    path = vdir / f"tower_v{version}.npz"
    tmp = vdir / f".tower_v{version}.tmp.npz"
    tower.save(tmp)
    os.replace(tmp, path)
    pointer = {"version": version, "path": path.name, "created_at": time.time(), **meta}
    tmp_ptr = vdir / ".LATEST.tmp"
    tmp_ptr.write_text(json.dumps(pointer))
    os.replace(tmp_ptr, vdir / "LATEST")
    for old in vdir.glob("tower_v*.npz"):
        if int(old.stem.removeprefix("tower_v")) <= version - KEEP_VERSIONS:
            old.unlink(missing_ok=True)
    return version


def load_version(artifacts_dir: Path, pointer: dict | None) -> NumpyTower:
    if pointer is None:
        return NumpyTower.load(artifacts_dir / "tower.npz")
    return NumpyTower.load(versions_dir(artifacts_dir) / pointer["path"])
