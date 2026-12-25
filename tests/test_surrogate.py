import pandas as pd
import pytest

from model.room_dynamics import euler_loop
from model.surrogate import make_dataset, fit_surrogate


def test_surrogate_recovers_heat_capacitance():
    it_heat = [15000] * 50 + [6000] * 50 + [15000] * 50 + [6000] * 50
    temps = euler_loop(26, 22, 10, it_heat, 1.4906, 200000)
    df = pd.DataFrame({"temp_return": temps[:-1], "it_heat": it_heat, "temp_outside": [15] * len(it_heat)})
    X, y = make_dataset(df) 
    model = fit_surrogate(X, y)
    assert 10 / model.coef_[1] == pytest.approx(200000)