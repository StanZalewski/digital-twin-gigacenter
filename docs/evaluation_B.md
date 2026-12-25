# Evaluation of the digital state

All data are synthetic. Every number is the mean of 30 random racks with its 95 % confidence interval (t distribution, no
interval when it is below 0.005). The error is the RMSE of the return air temperature in degC, against the true temperature.

To repeat it (about 10 min, then a few seconds):

```
python -m scripts.evaluate --seeds 30
cp data/generated/evaluation/{summary,answers}.csv docs/results/
python -m scripts.plot_evaluation
```

The tables behind this page are in docs/results/.

## Protocol

- Every seed is another rack: C from 150 to 300 kJ/K, air flow from 1.3 to 1.6 kg/s, other noise, another hour of the fault.
  The twin starts with C = 200 kJ/K and 1.49 kg/s for all of them.
- Blocks of time: day 1 is for the calibration, day 2 is healthy, on day 3 a fault starts between 6 and 16 h. The error of day
  3 is counted from the fault to midnight. The twin never sees later data.
- Four methods: the last reading of the thermometer, the Kalman filter with the assumed parameters, the same filter calibrated
  on day 1, and the complete twin that also detects drift.
- The settings of the twin were chosen before with other seeds. A first evaluation (seeds 1000 to 1029) showed one bug: a fan
  sensor that shows 0 gave errors above 2 degC when the thermometer was already dropped. It was fixed. A second evaluation (seeds
  2000 to 2029) showed false alarms in 12 of 30 racks with the three effects of section 1. The alarm was changed with other
  seeds (docs/false_alarms.md), and all numbers here come from new seeds (6000 to 6029).

## 1. The honest question: what if the rack is not model A?

The generator and the filter use the same model, so a result on these data is too good. In data/mismatch.py the rack gets
three effects that the filter does not know: a second thermal mass, a thermometer with a time constant of 60 s, and up to
600 W of heat that no meter sees.

![Healthy rack, day 2](figures/evaluation_healthy.png)

Healthy rack, day 2:

| the real rack has | thermometer | Kalman filter | + calibration | + drift detection | truth within 2 std |
|---|---|---|---|---|---|
| same model | 0.50 | 0.41 ± 0.09 | 0.06 | 0.06 | 98% |
| second thermal mass | 0.50 | 0.42 ± 0.09 | 0.09 | 0.09 | 96% |
| slow thermometer | 0.51 | 0.41 ± 0.09 | 0.09 | 0.09 | 96% |
| hidden heat | 0.50 | 0.54 ± 0.13 | 0.08 | 0.08 | 94% |
| all three | 0.51 | 0.55 ± 0.12 | 0.14 | 0.14 | 93% |
| all three, twice as large | 0.53 | 0.74 ± 0.14 | 0.23 | 0.23 | 91% |

- With all three effects the error grows from 0.06 to 0.14 degC, 2.4 times. It is still 3.6 times smaller than the error of the
  thermometer.
- With effects twice as large it is 0.23 degC, and the margin is too narrow: 91 % instead of 95 %.
  It would be narrower still, but the twin says "cannot tell" after most alarms and makes the margin wider.
- False alarms in three days: 0 of 30 racks in the first five rows, 29 of 30 in the last one, all of them with "cannot tell". With 200 racks per row and four kinds of detector: docs/false_alarms.md.

## 2. What every step brings

Healthy rack that obeys the model, by block:

| block | thermometer | Kalman filter | + calibration | + drift detection |
|---|---|---|---|---|
| day 1 | 0.99 | 0.41 | 0.41 | 0.41 |
| day 2 | 0.50 | 0.41 | 0.06 | 0.06 |
| day 3, from the hour of the fault | 0.50 | 0.46 | 0.06 | 0.06 |

- The calibration brings the most: 0.41 to 0.06 degC. The size of this step depends on how wrong the assumptions are, so on the
  range of racks that we have chosen.
- On day 1 nothing is calibrated yet, so the last three methods are the same.
- Drift detection brings nothing on a healthy rack. It is needed only after a fault.

## 3. After a fault

![After every fault](figures/evaluation_faults.png)

The rack obeys model A:

| fault | thermometer | Kalman filter | + calibration | + drift detection | truth within 2 std |
|---|---|---|---|---|---|
| healthy | 0.50 | 0.46 ± 0.10 | 0.06 | 0.06 | 97% |
| thermometer silent 6 h | 1.39 ± 0.50 | 0.52 ± 0.12 | 0.06 | 0.06 | 97% |
| thermometer frozen | 4.04 ± 0.33 | 0.55 ± 0.13 | 0.19 ± 0.04 | 0.08 ± 0.01 | 95% |
| thermometer +1 degC | 1.12 | 0.42 ± 0.09 | 0.19 ± 0.01 | 0.08 | 98% |
| thermometer +1 degC, 20 min | 0.52 | 0.46 ± 0.10 | 0.07 | 0.07 | 97% |
| 1 % error codes | 4.48 ± 0.09 | 0.46 ± 0.10 | 0.06 | 0.06 | 97% |
| power meter +1.5 kW | 0.50 | 0.60 ± 0.11 | 0.85 ± 0.02 | 0.24 ± 0.01 | 97% |
| power meter frozen | 0.50 | 0.48 | 0.05 | 0.05 | 99% |
| power meter shows 0, 1 h | 0.50 | 0.46 ± 0.09 | 0.06 | 0.06 | 98% |
| fan sensor shows 0, 1 h | 0.50 | 0.46 ± 0.09 | 0.14 ± 0.01 | 0.14 ± 0.01 | 97% |
| inlet sensor +1 degC | 0.50 | 0.62 ± 0.11 | 0.83 | 0.24 ± 0.01 | 94% |
| air flow -10 % | 0.50 | 1.17 ± 0.19 | 0.80 ± 0.02 | 0.26 ± 0.02 | 95% |
| supply air +-0.5 degC | 0.50 | 0.46 ± 0.10 | 0.06 | 0.06 | 97% |

The rack has all three effects:

| fault | thermometer | Kalman filter | + calibration | + drift detection | truth within 2 std |
|---|---|---|---|---|---|
| healthy | 0.51 | 0.63 ± 0.14 | 0.15 ± 0.01 | 0.15 ± 0.01 | 94% |
| thermometer silent 6 h | 1.43 ± 0.51 | 0.72 ± 0.16 | 0.15 ± 0.01 | 0.15 ± 0.01 | 91% |
| thermometer frozen | 4.17 ± 0.35 | 0.74 ± 0.17 | 0.23 ± 0.04 | 0.16 ± 0.01 | 82% |
| thermometer +1 degC | 1.13 | 0.56 ± 0.13 | 0.22 ± 0.01 | 0.16 | 92% |
| thermometer +1 degC, 20 min | 0.54 | 0.63 ± 0.14 | 0.15 | 0.15 | 94% |
| 1 % error codes | 4.47 ± 0.09 | 0.63 ± 0.14 | 0.15 ± 0.01 | 0.15 ± 0.01 | 94% |
| power meter +1.5 kW | 0.51 | 0.51 ± 0.08 | 0.87 ± 0.02 | 0.27 ± 0.01 | 94% |
| power meter frozen | 0.51 | 0.49 | 0.14 ± 0.01 | 0.14 ± 0.01 | 95% |
| power meter shows 0, 1 h | 0.51 | 0.63 ± 0.13 | 0.15 ± 0.01 | 0.15 ± 0.01 | 94% |
| fan sensor shows 0, 1 h | 0.51 | 0.62 ± 0.13 | 0.19 ± 0.01 | 0.19 ± 0.01 | 93% |
| inlet sensor +1 degC | 0.51 | 0.52 ± 0.08 | 0.81 ± 0.01 | 0.28 ± 0.01 | 92% |
| air flow -10 % | 0.51 | 1.48 ± 0.20 | 0.85 ± 0.02 | 0.34 ± 0.03 | 92% |
| supply air +-0.5 degC | 0.51 | 0.63 ± 0.14 | 0.15 ± 0.01 | 0.15 ± 0.01 | 91% |

- Without drift detection the calibrated filter becomes worse than the bare thermometer after three faults: clogged air
  filter, wrong power meter and wrong inlet sensor (0.8 against 0.5 degC). With it the error is 0.24 to 0.34.
- Most of this error comes from the first hour after the fault, before the twin reacts. The alarm waits longer than in the
  evaluation before (90 min of data instead of 30), so the error after clogging is 0.26 instead of 0.21. This is the price of
  fewer false alarms.
- In the other cases the calibrated filter alone is as good, or the difference is small.
- A frozen thermometer in a rack that is not model A: the error is small (0.16), but the margin is too narrow, 82 %. The model works alone
  then and does not know its own error. A thermometer that is wrong by a constant still shows when the model drifts away, so the margin
  is better there, 92 %.

## 4. Does the twin name the right cause?

Number of racks out of 30. "Right" for healthy racks, silent sensors and other cases without a lasting fault is "no alarm".

The rack obeys model A:

| fault | right cause | cannot tell | wrong cause | no alarm |
|---|---|---|---|---|
| healthy | 0 | 0 | 0 | 30 |
| thermometer silent 6 h | 0 | 0 | 0 | 30 |
| thermometer frozen | 30 | 0 | 0 | 0 |
| thermometer +1 degC | 30 | 0 | 0 | 0 |
| thermometer +1 degC, 20 min | 0 | 0 | 0 | 30 |
| 1 % error codes | 0 | 0 | 0 | 30 |
| power meter +1.5 kW | 30 | 0 | 0 | 0 |
| power meter frozen | 0 | 0 | 0 | 30 |
| power meter shows 0, 1 h | 0 | 0 | 0 | 30 |
| fan sensor shows 0, 1 h | 0 | 0 | 0 | 30 |
| inlet sensor +1 degC | 30 | 0 | 0 | 0 |
| air flow -10 % | 30 | 0 | 0 | 0 |
| supply air +-0.5 degC | 0 | 0 | 0 | 30 |

The rack has all three effects:

| fault | right cause | cannot tell | wrong cause | no alarm |
|---|---|---|---|---|
| healthy | 0 | 0 | 0 | 30 |
| thermometer silent 6 h | 0 | 1 | 0 | 29 |
| thermometer frozen | 30 | 0 | 0 | 0 |
| thermometer +1 degC | 30 | 0 | 0 | 0 |
| thermometer +1 degC, 20 min | 0 | 0 | 0 | 30 |
| 1 % error codes | 0 | 0 | 0 | 30 |
| power meter +1.5 kW | 30 | 0 | 0 | 0 |
| power meter frozen | 0 | 0 | 0 | 30 |
| power meter shows 0, 1 h | 0 | 0 | 0 | 30 |
| fan sensor shows 0, 1 h | 0 | 0 | 0 | 30 |
| inlet sensor +1 degC | 30 | 0 | 0 | 0 |
| air flow -10 % | 30 | 0 | 0 | 0 |
| supply air +-0.5 degC | 0 | 0 | 0 | 30 |

- Lasting faults: the right cause in 150 of 150 racks that obey the model, and in 150 of 150 with the three effects. From 150 of
  150 one can only say that the true share is above 97.5 % (Wilson interval, 95 %), and only for faults of this size.
- An error of 20 min gives no alarm any more. The price: the twin also says nothing about it.
- During 6 h without a thermometer one rack of 30 with the three effects gets an alarm without a cause.

## 5. Thirty days with four faults

One rack with all three effects, one seed (8000), `python -m scripts.long_run`. This is an example that shows what happens in which order, and
not a statistic. How good the sensors have to be: docs/sensitivity.md.

![Thirty days](figures/long_run.png)

- The filter gets clogged from day 5 on and loses 12 % of the air in 7.4 days. The twin follows in steps: -3, -6, -9 %. When the filter is
  cleaned, it writes a new version with 0 % 1.2 h later.
- Twice the twin says "cannot tell" during the slow clogging and drops its thermometer for a few hours. The fault is then still too small to
  separate the causes.
- The wrong thermometer and the wrong power meter are found within 1.2 h and named correctly. A silent thermometer of 12 h raises no alarm.
- The error of the twin stays between 0.13 and 0.25 degC after day 1, the thermometer is between 0.50 and 3.9.
- Two weak points. During the 12 h without a thermometer the margin contains the truth in only 85 % of the rows of that day. And the
  power meter is replaced on day 23, but the twin never uses it again: it only checks a dropped thermometer, not a dropped power meter.

## 6. Two faults in one rack

30 racks with all three effects (seeds 9000 to 9029), 33 combinations, 990 runs, about 6 min: `python -m scripts.two_faults`. The faults are
air flow -10 %, thermometer +1 degC, power meter +1.5 kW and inlet sensor +1 degC. The second sensor reads too much or too little.
The table is docs/results/two_faults.csv.

The second fault comes 4 h after the first one:

| first fault | both causes named | only one | RMSE after the second fault | truth within 2 std |
|---|---|---|---|---|
| air flow -10 % | 173 of 180 | 4 (and 3 "cannot tell") | 0.25 to 0.42 | 82 to 91 % |
| inlet sensor | 150 of 150 | 0 | 0.20 to 0.35 | 85 to 92 % |
| power meter | 31 of 150 | 119 | 0.18 to 0.54 | 96 to 100 % |
| thermometer | 0 of 150 | 150 | 0.98 to 1.12 | 45 to 98 % |

Both faults start at the same moment (360 runs): both causes are named in 7 runs, one in 105, 159 times the answer is "cannot tell", 3 answers are
wrong and 86 times there is no alarm.

- **The twin seldom names a wrong cause: 3 of 990 runs.** But it often knows only half of the truth.
- **The thermometer is the sensor that must not break first.** Without it nothing corrects the model, so the second fault costs about 1 degC. The wrong
  thermometer still shows that something has changed, and the margin grows. Before this test the margin did not grow: it contained
  the truth in 0 % of the rows, now in 97 to 98 % when the two errors add up.
- **Errors that cancel each other are invisible.** A thermometer that reads 1 degC too much together with a power meter or an inlet sensor that makes the
  model 1 degC too warm: no alarm in 59 of 60 runs, an error of 1 degC and a margin that contains the truth in 0 % of the rows. When they come one after the
  other it is 45 to 60 %. The witnesses would see it, but the twin asks them only after an alarm. Asking them all the time is the next thing to build.
- **Errors that cancel each other partly are found late.** Air flow -10 % makes the air 0.8 degC warmer, and a thermometer that reads 1 degC too
  little at the same moment hides it. The difference is small, so the alarm comes later, in some racks more than 10 h. By then the flow meter is often ignored, because it
  was already different before the alarm. 22 of 30 times the twin says "cannot tell", 5 times it names only one cause, 3 times a wrong one. The error is 0.99 degC and the margin contains the truth in
  25 % of the rows. The same cure helps here.

## 7. Days that the twin has not seen

The load above is the same rectangle every day, also on day 1. Here a healthy rack gets a new kind of day 3: 30 racks (seeds 9100 to 9129), four days,
240 runs, about 45 s: `python -m scripts.unusual_days`. The table is docs/results/unusual_days.csv.

When the rack obeys the model, nothing happens: no alarm in 120 runs, an error of 0.04 to 0.06 degC. When the rack has all three effects:

| day 3 | RMSE | truth within 2 std | racks with an alarm | with a wrong cause |
|---|---|---|---|---|
| 30 % of the usual load | 0.24 | 95 % | 30 of 30 | 0 |
| 130 % of the usual load | 0.19 | 92 % | 11 of 30 | 0 |
| another load every 30 min | 0.36 | 77 % | 28 of 30 | 2 |
| supply air 3 degC warmer | 0.17 | 92 % | 0 of 30 | 0 |

- **A new load looks like a fault.** Day 1 hides the heat that no meter sees in the air flow and in the offset. This is right only for the loads of day 1. A quiet
  weekend is enough for an alarm in every one of these racks. The alarm is false, and the calibration needs days with other loads.
- **The twin does not blame the thermometer for it any more.** No witness sees a wrong thermometer, and no witness sees a wrong model. The first version always
  said "thermometer is wrong": a wrong cause in 30 of 30 racks with a small load and in 16 of 30 with random loads, and a margin that contained the truth in 64 % of the
  rows with a small load. Now a difference below 0.5 degC gives "cannot tell: thermometer is wrong or the model does not fit this load".
- The price: a thermometer that is really wrong by less than 0.5 degC gets "cannot tell" too.
- With random loads the margin is too narrow, 77 %. The errors after every load step do not have time to disappear.

## Limits of this evaluation

- The faults and the size of the three effects are our assumptions. A real rack can have others.
- One rack, three days, the same rectangular load every day, except in section 7.
- The server thermometer follows the formula that the twin assumes. Only its parameters are unknown to the twin.
- The real proof needs data from a real rack.
