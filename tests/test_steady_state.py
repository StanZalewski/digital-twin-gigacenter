import pytest

from model.steady_state import temp_rise


def test_temp_rise_matches_hand_calculation():
    # 100 kW of IT heat, 10 kg/s of air -> about 9.94 degC (checked by hand)
    assert temp_rise(100_000, 10) == pytest.approx(9.937, abs=0.01)


def test_temp_rise_rejects_zero_air_flow():
    # No air flow is physically meaningless, so the function must raise
    with pytest.raises(ValueError, match="No air flow"):
        temp_rise(100_000, 0)
