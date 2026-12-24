"""Scenario: the PI controller of model A changes the air flow to hold the temperature."""
import pandas as pd

from model.control import PIController
from model.cooling import RACK_M_DOT_MAX
from model.simulation import run_simulation_controlled
from scripts.one_rack_check import HEAT_CAPACITANCE, RACK_TEMP_NIGHT, STEP, TEMP_SUPPLY
from scripts.rack_control_check import K_I, K_P, TEMP_REF

HEAT_ESTIMATE_SHARE = 0.8  # -, the controller sees 80 % of the true IT heat


def add_pi_control(truth: pd.DataFrame) -> pd.DataFrame:
    """Recompute the run of one rack with the air flow chosen by the PI controller."""
    temp_return, cooling_power, air_mass_flow = run_simulation_controlled(
        RACK_TEMP_NIGHT, truth["temp_outside"].tolist(), TEMP_SUPPLY,
        truth["it_heat"].tolist(), TEMP_REF, RACK_M_DOT_MAX, HEAT_CAPACITANCE, STEP,
        it_heat_estimate_list=(HEAT_ESTIMATE_SHARE * truth["it_heat"]).tolist(),
        pi_controller=PIController(K_P, K_I, RACK_M_DOT_MAX),
    )
    controlled = truth.copy()
    controlled["temp_return"] = temp_return[:-1]
    controlled["cooling_power"] = cooling_power
    controlled["air_mass_flow"] = air_mass_flow
    controlled["fan_speed"] = controlled["air_mass_flow"] / RACK_M_DOT_MAX
    return controlled
