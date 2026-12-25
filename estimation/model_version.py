"""One row of the log of model versions."""
from dataclasses import dataclass


@dataclass(frozen=True)
class ModelVersion:
    """Model parameters of one rack and the moment from which they are used."""

    rack_id: int
    version: int
    valid_from_s: float
    heat_capacitance: float   # J/K
    air_mass_flow: float      # kg/s, at the nominal fan speed
    inlet_offset: float       # degC, added to the inlet sensor
    server_offset: float      # degC, server thermometer minus inlet air without any heat
    server_resistance: float  # degC/W, warming of a server at the nominal air flow
    server_exponent: float    # -, warming ~ air flow ** -exponent
    thermometer_offset: float  # degC, how much a wrong thermometer reads too much, NaN if frozen
    uses_thermometer: bool    # False = the model works without it
    uses_power_meter: bool    # False = the heat comes from the server thermometer
    fan_can_repeat: bool      # True = a fan sensor that repeats its value is not frozen
    knows_cause: bool         # False = several causes fit, the margin covers all of them
    reason: str
