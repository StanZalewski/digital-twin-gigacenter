"""Show why the sensor delays have to be corrected before the calibration of C."""
import logging

from data.generate import OUTPUT_DIR, add_sensor_faults, simulate_truth
from data.sync import synchronize
from data.telemetry import make_raw_telemetry
from estimation.calibrate import calibrate
from estimation.kalman import log_error, run_kalman_filter
from scripts.one_rack_check import HEAT_CAPACITANCE

logger = logging.getLogger(__name__)


def sync_check() -> None:
    """Compare the calibration and the filter on ideal, synchronized and raw times."""
    truth = simulate_truth()
    measurements = add_sensor_faults(truth)
    telemetry = make_raw_telemetry(measurements)
    synced = synchronize(telemetry)
    not_corrected = synchronize(telemetry, correct_delay=False)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    telemetry.to_csv(OUTPUT_DIR / "raw_telemetry.csv", index=False)
    synced.to_csv(OUTPUT_DIR / "synced.csv", index=False)

    logger.info("Messages: %d, rows after sync: %d", len(telemetry), len(synced))
    logger.info("True C:                    %.0f J/K", HEAT_CAPACITANCE)
    tables = {
        "ideal data": measurements,
        "synchronized": synced,
        "delay not corrected": not_corrected,
    }
    for name, table in tables.items():
        fit = calibrate(table)
        logger.info("C, %-23s %.0f J/K +- %.0f %%", f"{name}:", fit.heat_capacitance,
                    100 * fit.heat_capacitance_error)

    true_temp = synced[["time_s"]].merge(truth, on="time_s", how="left")["temp_return"]
    log_error("Filter, synced", run_kalman_filter(synced)["temp_return_est"] - true_temp)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    sync_check()
