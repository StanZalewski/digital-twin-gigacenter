from dataclasses import replace

import pandas as pd
import pytest

from data.generate import simulate_truth
from estimation.digital_state import run_digital_state
from scripts import unusual_days
from scripts.one_rack_check import RACK_POWER_DAY
from scripts.unusual_days import DAY_3_S, DAYS, run_day, summarize_days


@pytest.mark.parametrize("day", DAYS)
def test_only_day_3_is_unusual(day):
    truth = simulate_truth(n_days=3)
    changed = DAYS[day](truth, 1)

    is_day_3 = truth["time_s"] >= DAY_3_S
    pd.testing.assert_frame_equal(changed[~is_day_3], truth[~is_day_3], check_dtype=False)
    assert not changed[is_day_3].equals(truth[is_day_3])


def test_random_load_stays_in_its_range():
    changed = DAYS["another load every 30 min"](simulate_truth(n_days=3), 1)

    share = changed.loc[changed["time_s"] >= DAY_3_S, "it_heat"] / RACK_POWER_DAY
    assert share.between(0.3, 1.1).all()
    assert share.nunique() == 48


def test_a_small_load_is_not_a_broken_thermometer():
    row = run_day(("all three", "30 % of the usual load", 9100))

    assert row["alarm"] and not row["wrong_cause"]
    assert row["covered"] > 0.8


def test_model_that_fits_gives_no_alarm_on_a_small_load():
    assert not run_day(("same model", "30 % of the usual load", 9100))["alarm"]


@pytest.mark.parametrize("reason, is_wrong", [
    ("thermometer is wrong, not used any more", True), ("cannot tell: a or b", False)])
def test_every_sure_answer_on_a_healthy_rack_is_wrong(reason, is_wrong, monkeypatch):
    def twin_with_an_alarm(measurements):
        state, versions = run_digital_state(measurements)
        alarm = replace(versions[-1], valid_from_s=DAY_3_S, knows_cause=is_wrong, reason=reason)
        return state, [*versions, alarm]

    monkeypatch.setattr(unusual_days, "run_digital_state", twin_with_an_alarm)
    row = run_day(("same model", "supply air +3 degC", 9100))

    assert (row["alarm"], row["wrong_cause"]) == (True, is_wrong)


def test_summary_counts_racks():
    run = {"generator": "g", "day": "d", "rmse": 0.2, "covered": 0.9}
    runs = pd.DataFrame([run | {"seed": 1, "alarm": True, "wrong_cause": False},
                         run | {"seed": 2, "alarm": True, "wrong_cause": True}])

    row = summarize_days(runs).iloc[0]
    assert (row["racks"], row["alarms"], row["wrong_cause"]) == (2, 2, 1)
