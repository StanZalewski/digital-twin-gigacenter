# False alarms of the drift detector

All data are synthetic. The old detector raised an alarm on almost half of the healthy racks that do not follow model A exactly.
This page says why, what we changed, and what it costs.

To repeat the measurement (10 000 runs, about 25 min on 4 cores): `python -m scripts.compare_detectors`. The table behind this page
is docs/results/detectors.csv.

## Why healthy racks raised alarms

The alarm looks at the difference between the thermometer and the estimate. We checked three possible reasons:

1. A constant offset of a sensor. No: the calibration on day 1 removes it, the mean difference on healthy days is 0.
2. A real change of the rack. No: the racks were healthy.
3. An error of the model that comes back every day. Yes. A real rack has a second thermal mass, a slow thermometer and heat that
   no meter sees. After every load step it moves differently than the model for about 40 min. The differences of day 1 and day 2
   have a correlation of 0.62, a fault would not repeat like this.

In a window of 30 min such a transition is the majority, in a window of 90 min it is a minority, and a median ignores a minority.

## What we compared

| detector | in two sentences | settings |
|---|---|---|
| old | Median difference of the last 30 min. Alarm above 0.3 degC. | 30 min, 0.3 degC |
| **new** | The same median over 90 min, so the 40 min after a load step cannot win. Alarm above 0.25 degC. | 90 min, 0.25 degC |
| CUSUM (Page 1954) | Add up all differences that are larger than usual, start again from 0 when the sum gets negative. Alarm when the sum is large. | forgives 0.5 standard deviations, limit 60 |
| bias as a state (Friedland 1969) | The filter also estimates an unknown heat in watts. Alarm when this heat is too large. | start 300 W, change 10 W per step, limit 600 W |

The settings were chosen on 100 racks (seeds 3000 to 3099). The numbers below come from 200 other racks (seeds 4000 to 4199). Day 1
is the calibration, days 2 to 4 are watched, a fault starts on day 3 between 6 and 16 h.

## False alarms

Healthy racks with at least one alarm in three days, out of 200, with the 95 % Wilson interval:

| the rack has | old | new | CUSUM | bias as a state |
|---|---|---|---|---|
| same model | 0 (0–2 %) | 0 (0–2 %) | 0 (0–2 %) | 0 (0–2 %) |
| second thermal mass | 33 (12–22 %) | 0 (0–2 %) | 0 (0–2 %) | 0 (0–2 %) |
| all three effects | 97 (42–55 %) | 2 (0–4 %) | 0 (0–2 %) | 0 (0–2 %) |
| all three, the load starts at another hour every day | 138 (62–75 %) | 50 (20–31 %) | 12 (3–10 %) | 7 (2–7 %) |
| all three, twice as large | 200 (98–100 %) | 200 (98–100 %) | 144 (65–78 %) | 108 (47–61 %) |

## What it costs

Nine faults per rack: less air (10 %, 5 %, 10 % slowly within 12 h), a wrong or frozen thermometer, a wrong power meter, a wrong
inlet sensor. A rack with a false alarm before the fault is not counted.

**Missed faults: 0 for every detector.** All faults here last until the end and are clearly larger than the smallest one that can
be seen, so this says nothing about smaller faults. The new alarm sees a loss of air from 3 % by day and from 6 % at night.

Median time from the fault to the alarm in hours, racks with all three effects (90 % of the racks are faster than the number in brackets):

| fault | old | new | CUSUM | bias as a state |
|---|---|---|---|---|
| air flow -10 % | 0.23 (0.33) | 0.53 (0.72) | 0.19 (0.41) | 0.17 (0.35) |
| air flow -5 % | 0.40 (0.92) | 0.91 (1.46) | 0.55 (2.01) | 0.42 (1.43) |
| air flow -10 % within 12 h | 3.71 (4.54) | 3.94 (4.86) | 4.64 (5.37) | 4.28 (5.00) |
| thermometer +1 degC | 0.18 (0.25) | 0.49 (0.66) | 0.14 (0.19) | 0.12 (0.19) |
| power meter +1.5 kW | 0.24 (0.29) | 0.56 (0.65) | 0.21 (0.25) | 0.18 (0.23) |
| inlet sensor +0.5 degC | 0.42 (0.57) | 1.02 (1.28) | 0.68 (1.20) | 0.53 (1.03) |
| thermometer frozen | 1.52 (9.57) | 0.73 (9.66) | 1.47 (9.04) | 1.54 (9.58) |

**A frozen thermometer is found late by all four.** While the load is constant, the frozen value is almost right, so the difference shows only
after the next load step, and that can take 10 h. The estimate hardly suffers (0.16 against 0.15 degC, docs/evaluation_B.md). The column
residual of features.csv is empty much earlier, about 20 min after the thermometer stops.

## Decision

The new alarm: the old one with a longer window. It removes 95 of 97 false alarms in the normal case, misses nothing in this test and
needs no new idea in the filter. The price is 15 to 40 min of waiting, which is acceptable for a clogged filter, not for a broken fan:
a rack without air has to be stopped by its own protection and not by a twin.

This rule was fixed before the 200 racks were calculated. The result also shows what speaks against it:

- When the load starts at another hour every day, a quarter of the healthy racks still raise an alarm.
- When a rack differs twice as much from the model, every healthy rack still raises one.
- The bias as a state is better in both cases and faster. It is the first thing to change if real racks look like these two rows.
  It would replace the filter equations, the calibration of the margin and the diagnosis, so we did not do it before we have real data.

## What we do not know

- The size of the three effects is our assumption. Real racks decide which row of the table is the right one.
- The faults of one rack use the same rack in every row, so the nine faults are not nine independent proofs.
- CUSUM assumes independent differences. Ours are not (see above), so its limit of 60 is tuned and has no textbook meaning. Yashchin
  (1993) treats this problem.
