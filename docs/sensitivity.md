# How bad can the sensors be?

All data are synthetic: 30 random racks (seeds 7000 to 7029), day 1 for the calibration, errors on the healthy day 2. Every number is the
mean RMSE in degC. To repeat it (1620 runs, about 5 min): `python -m scripts.sensitivity`. The table is docs/results/sensitivity.csv.

![Sensitivity](figures/sensitivity.png)

The figure shows racks with all three effects that the twin does not know (docs/evaluation_B.md). The twin has two opponents: the last
reading of the thermometer, and the mean of its last 5 min, which is what anybody would try first.

## When is the twin no longer better than the thermometer?

| what gets worse | same model | rack with all three effects |
|---|---|---|
| a better thermometer | noise of 0.05 degC: no difference (0.052 against 0.050), the thermometer wins in 18 of 30 racks | noise of 0.05 degC: the thermometer wins in 30 of 30 racks (0.11 against 0.14). At 0.125 degC the twin wins in all 30 |
| noise of all sensors up to 4 times | never, 0.23 against 2.0 | never, 0.27 against 2.0 |
| one reading every 90 s | still 3 times better | still 2.7 times better |
| one reading every 120 s | 0.40 against 0.52, worse in 2 of 30 racks | 0.43 against 0.54, worse in 5 of 30 racks |
| 75 % of the readings lost | still 2.7 times better | still 2.4 times better |
| 90 % of the readings lost | 0.40 against 0.53, worse in 5 of 30 | 0.47 against 0.56, worse in 7 of 30 |

Against the mean of 5 min the twin loses its advantage at the same places: with a reading every 120 s, or when 90 % are lost.

## What we learn

- **The twin is for ordinary sensors.** With a thermometer of 0.05 degC nobody needs a filter for the present temperature. The twin is then only
  useful when this thermometer is silent or wrong.
- **There is a cliff between 90 and 120 s.** After 90 s without news the twin treats the power meter, the fans and the inlet sensor as silent and
  trusts them much less. This limit (MAX_READING_AGE in estimation/inputs.py) was chosen for sensors that send every 30 s. We tried
  a limit of 6 min in 12 racks: 7 became better, but the mean error hardly changed (0.40 against 0.41) and the margin became too narrow (69 % instead of 93 %).
  So for slow sensors the limit has to follow the sensor, together with the calibration. This is not done.
- **Slow sensors cost alarms.** The alarm was tuned with a thermometer that sends every 10 s. The first version needed 270 readings in 90 min, so with one reading
  every 20 s or more it never worked, and it looked like "0 false alarms". Now the time counts and not the number of readings. In racks with all three effects the price is visible:
  4 of 30 healthy racks raise an alarm with a reading every 30 s, 10 with 60 s and 17 with 90 s (racks that obey the model: 0, 1 and 2).
  A loss of 10 % of the air is named in 30 of 30 racks in every case, but later: after 1.1 h with a reading every 10 s, 2.2 h with 30 s and 3.9 h with 90 s
  (median, seeds 7100 to 7129, docs/results/slow_sensors.csv). The twin never names a wrong cause here. From 120 s on the twin is not calibrated and gives no alarm at all.
- **The margin does not know that the sensors are bad.** The twin uses the noise of the data contract. With 4 times more noise its margin of 95 % contains the truth in
  only 80 % of the rows, and 29 or 30 of 30 healthy racks raise an alarm. With 2 times more noise it is already 84 to 87 %. The noise should be measured on day 1. This is not done either.
- **Fewer readings are not a problem by themselves.** Half of all readings can be lost, and the error grows from 0.14 to 0.16 degC.

## Limits

- All sensors get worse in the same way, and the readings are lost at random. Real networks lose many in a row, see "thermometer silent 6 h" in
  docs/evaluation_B.md.
- One kind of load, the rectangle of the data contract.
