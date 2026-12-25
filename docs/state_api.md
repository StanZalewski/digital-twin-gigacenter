# Digital state: interface for the KPIs and the dashboard

How module C reads the results of module B. All example values are synthetic. KPIs are not calculated here.

## Files

`python -m scripts.replay_check` writes one run to `data/generated/replay/`:

| file | use it for |
|------|------------|
| features.csv | KPIs, anomaly score, dashboard: the state and all inputs in one table |
| model_versions.csv | list of events: what the twin has changed, when and why |
| digital_state.csv | only the temperature estimate, the first five columns of features.csv |
| measurements.csv | sensor readings after the time synchronization, with gaps |
| truth.csv | only to check the results, a real rack has no such file |

With `--telemetry FILE` it reads another CSV file in the format of "raw telemetry" in docs/data_contract.md.

## Columns of features.csv

One row per time step (10 s) and rack.

| name | unit | meaning | when a sensor is silent |
|------|------|---------|-------------------------|
| time_s | s | time from the start of the run | always there |
| rack_id | - | rack number | always there |
| temp_return_est | degC | estimated return air temperature | always there, the model works alone |
| temp_return_std | degC | its standard deviation | grows, use it as the error bar |
| model_version | - | row of model_versions.csv used here | always there |
| it_heat | W | IT heat that the twin has used | last reading, after 90 s from the server thermometer |
| air_mass_flow | kg/s | air flow of the model at the measured fan speed | last reading of the fan sensor |
| temp_inlet | degC | inlet air with the correction of the twin | last reading |
| temp_rise | degC | temp_return_est - temp_inlet | always there |
| residual | degC | thermometer minus estimate, median of 30 min | NaN after 15 min of silence, the alarm uses 90 min |
| temp_outside | degC | outdoor air | last reading, NaN after 15 min |
| cooling_power | W | electric power of the cooling, share of this rack | last reading, NaN after 3 min |

## Rules

- NaN means "not known". Do not replace it with 0, a PUE with a cooling power of 0 looks perfect. Say how much time is missing.
- temp_return_est +- 2 * temp_return_std contains the truth in about 95 % of rows when the rack behaves like the model. When it
  does not, the share is lower, see docs/evaluation_B.md.
- Day 1 (time_s < 86400) uses model version 1, the assumptions. Its error can be 1 degC. Start the KPIs on day 2.
- it_heat is noisy (3 %). For KPIs use sums or means over at least 10 min.
- A row is final about 1 min after its time, because the slowest sensor is 60 s late. It never changes later.
- An alarm of the twin is a new row with version > 2 in model_versions.csv. `knows_cause = False` means that several causes
  fit. `uses_thermometer = False` means that the model works alone. When something else
  changes in this rack, there is no new row, only temp_return_std grows. Look at it, not only at the log.
- An empty residual means that the thermometer is silent or frozen. For a frozen one it comes after about 20 min, the row in
  model_versions.csv only after the next load step, in our runs up to 13 h later. Show it as "no thermometer".

## Example

model_versions.csv (rack 2, four of the columns):

```
rack_id,version,valid_from_s,reason
2,1,0.0,initial assumptions
2,2,86400.0,C (+-4%) and air flow calibrated on day 1
2,3,133840.0,"air flow changed, -11% since day 1, alarm at 36.66 h"
```

features.csv (rounded):

```
time_s,rack_id,temp_return_est,temp_return_std,model_version,it_heat,air_mass_flow,temp_inlet,temp_rise,residual,temp_outside,cooling_power
136800.0,1,32.463,0.124,2,14019.664,1.495,22.779,9.684,0.071,21.72,1238.36
136800.0,2,34.217,0.118,3,15086.096,1.317,22.988,11.229,-0.054,21.72,1161.014
```

Reading it:

```python
from pathlib import Path

import pandas as pd

from estimation.features import load_features

REPLAY_DIR = Path("data/generated/replay")
DAY_2_S = 24 * 3600

rack_2 = load_features(REPLAY_DIR / "features.csv", rack_id=2, start_s=DAY_2_S)
hourly = rack_2.groupby(rack_2["time_s"] // 3600)[["temp_return_est", "it_heat"]].mean()

versions = pd.read_csv(REPLAY_DIR / "model_versions.csv")
alarms = versions[versions["version"] > 2]
```

Without files: `state, versions = run_digital_state(measurements)`, then `build_features(measurements, state, versions)`.
