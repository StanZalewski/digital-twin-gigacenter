"""Replay saved telemetry through the whole pipeline and save the digital state."""
import argparse
import logging
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from data.generate import OUTPUT_DIR, add_sensor_faults
from data.racks import coupling_matrix, simulate_racks
from data.replay import read_telemetry, replay
from data.telemetry import make_raw_telemetry
from estimation.features import build_features
from estimation.live import LiveTwin

logger = logging.getLogger(__name__)

REPLAY_DIR = OUTPUT_DIR / "replay"  # all files in it describe the same run
N_RACKS, CLOGGED_RACK = 3, 2


def make_example(output_dir: Path) -> Path:
    """Save synthetic telemetry of three racks, one of them loses 10 % of its air on day 2."""
    truth = simulate_racks(coupling_matrix(N_RACKS), clogged_rack=CLOGGED_RACK)
    truth.to_csv(output_dir / "truth.csv", index=False)
    path = output_dir / "raw_telemetry.csv"
    make_raw_telemetry(add_sensor_faults(truth)).to_csv(path, index=False)
    return path


def replay_check(path: Path, every_h: float, output_dir: Path) -> None:
    """Update the digital state every few hours, log new model versions and save the result."""
    twin = LiveTwin()
    seen, tables, states = set(), [], []
    for now_s, new_rows in replay(read_telemetry(path), every_h * 3600):
        states.append(twin.update(new_rows))
        tables.append(new_rows)
        logger.info("%5.1f h: %d new rows", now_s / 3600, len(new_rows))
        for version in twin.versions:
            key = (version.rack_id, version.version)
            if key not in seen:
                logger.info("         rack %d, version %d: %s", *key, version.reason)
                seen.add(key)

    measurements = pd.concat(tables, ignore_index=True)
    state = pd.concat(states, ignore_index=True)
    log = pd.DataFrame([asdict(version) for version in twin.versions])
    measurements.to_csv(output_dir / "measurements.csv", index=False)
    state.to_csv(output_dir / "digital_state.csv", index=False)
    log.to_csv(output_dir / "model_versions.csv", index=False)
    features = build_features(measurements, state, twin.versions)
    features.to_csv(output_dir / "features.csv", index=False)
    logger.info("Saved in %s", output_dir)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--telemetry", type=Path, help="CSV file, default: a synthetic example")
    parser.add_argument("--every", type=float, default=6, help="hours between two updates")
    args = parser.parse_args()
    if args.every <= 0:
        parser.error("--every must be positive")
    REPLAY_DIR.mkdir(parents=True, exist_ok=True)
    replay_check(args.telemetry or make_example(REPLAY_DIR), args.every, REPLAY_DIR)
