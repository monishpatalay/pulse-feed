"""Train + evaluate on the fixture in subprocesses, exactly as `make train eval` does."""

import json
import os
import subprocess
import sys


def test_train_and_eval_write_reports(cfg):
    env = {
        **os.environ,
        "PULSE_RAW_DIR": str(cfg.raw_dir),
        "PULSE_ARTIFACTS_DIR": str(cfg.artifacts_dir),
        "PULSE_REPORTS_DIR": str(cfg.reports_dir),
        "PULSE_EPOCHS": "2",
        "PULSE_BATCH_SIZE": "256",
        "PULSE_BOOTSTRAP_SAMPLES": "5",
    }
    for module in ("pulse.train", "pulse.eval.offline"):
        subprocess.run([sys.executable, "-m", module], env=env, check=True)
    ranking = json.loads((cfg.reports_dir / "ranking.json").read_text())
    retrieval = json.loads((cfg.reports_dir / "retrieval.json").read_text())
    assert ranking["serving_ranker"] in ("blend", "lambdarank", "tower")
    # The fixture plants a user->tag preference; the two-tower must beat chance on it.
    assert ranking["models"]["two_tower"]["auc_click"]["value"] > 0.55
    assert "recall@300" in retrieval["metrics"]
    assert (cfg.reports_dir / "results.md").read_text().startswith("# Results")
