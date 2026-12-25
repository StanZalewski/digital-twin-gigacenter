# Chapter B, paragraph by paragraph

A plan, not a text: for every paragraph one sentence that it has to prove, the number or figure that proves it, and the source. All
numbers are from synthetic data. "30 racks" are 30 random racks, details in docs/evaluation_B.md. Keys in brackets: docs/references.bib.

Suggested length: 8 to 10 pages with 6 figures.

## 1. Task and honest name (1 page)

| paragraph | claim in one sentence | number or figure | source |
|---|---|---|---|
| 1.1 Task | Module B turns late and broken sensor readings into one temperature with a margin that module C can use. | module diagram of README.md | project sheet, docs/coverage_B.md |
| 1.2 Name | Today module B is a digital shadow, because nothing goes back to the rack. | table model / shadow / twin | [kritzinger2018], [barbie2024], docs/design_decisions_B.md |
| 1.3 Data | All data are synthetic, so we know the truth and can measure the error, but we cannot prove that real racks behave like this. | list of assumptions | docs/data_contract.md |

## 2. From sensors to one table (1 page)

| paragraph | claim in one sentence | number or figure | source |
|---|---|---|---|
| 2.1 Contract | Missing means empty and never zero, and every column has a unit. | table of the sensors with period and delay | docs/data_contract.md |
| 2.2 Time | A reading belongs to the time when it was measured, not when it arrived. | C is 14 % too large without the correction (one run, `scripts.sync_check`) | docs/time_sync.md |
| 2.3 Unknown delay | The delay of the thermometer can be found from load steps, if the rack behaves like the model. | ±8.5 s from one day, ±2.9 s from a week; 11 s too small on other racks | [kelly2021], docs/time_sync.md |

## 3. Model and filter (1.5 pages)

| paragraph | claim in one sentence | number or figure | source |
|---|---|---|---|
| 3.1 Balance | One heat balance with one thermal mass is enough for the slow part of the behaviour. | equation (1), time constant 133 s | [erden2015], [vangilder2013], docs/derivations_B.md |
| 3.2 Filter | The filter predicts with the model, corrects with the thermometer and says how sure it is. | equations (2) to (6) | [kalman1960], docs/derivations_B.md |
| 3.3 Silence | With a silent thermometer the estimate still follows a load step, because the power is measured. | figures/silent_sensor.png | `scripts.plot_chapter` |
| 3.4 Result | On a healthy day the twin is 8.6 times better than the bare thermometer when the rack obeys the model. | 0.06 against 0.50 degC, 30 racks | docs/evaluation_B.md, section 1 |

## 4. Calibration (1 page)

| paragraph | claim in one sentence | number or figure | source |
|---|---|---|---|
| 4.1 Method | C and the air flow are fitted once on day 1 and tested on later days. | time blocks: day 1, day 2, day 3 | docs/derivations_B.md, chapter 5 |
| 4.2 Value | Calibration brings more than the filter alone. | 0.41 degC before, 0.06 after | docs/evaluation_B.md, section 2 |
| 4.3 Limit | C shows only when the load changes, so one day gives it only to about 6 %. | 6.1 % after 1 day, 3.0 % after 7 days, 100 racks | docs/time_sync.md |

## 5. Alarm and cause (2 pages)

| paragraph | claim in one sentence | number or figure | source |
|---|---|---|---|
| 5.1 Need | Without an alarm a calibrated filter becomes worse than the thermometer after a fault. | clogged filter: 0.80 against 0.50 degC, with the alarm 0.26 | figures/evaluation_faults.png |
| 5.2 False alarms | The first alarm called healthy racks broken, because a real rack does not follow the model for about 40 min after a load step. | 97 of 200 racks | docs/false_alarms.md |
| 5.3 Choice | A median of 90 min removes nearly all of them and costs 15 to 40 min. | 2 of 200, figures/false_alarms.png | [page1954], [friedland1969], [yashchin1993], [wilson1927] |
| 5.4 Cause | One balance cannot say what is wrong, so three sensors that the filter does not use decide. | table of causes and witnesses, 150 of 150 lasting faults right | docs/derivations_B.md, chapter 7 |
| 5.5 "Cannot tell" | When two causes fit, saying so is safer than guessing, because the margin then covers both. | wrong power meter without a server thermometer: error 1.02 degC, margin 1.02 degC, without the answer 0.07 (one run) | estimation/diagnosis.py |

## 6. State over time (1 page)

| paragraph | claim in one sentence | number or figure | source |
|---|---|---|---|
| 6.1 Log | The measurements and the version log give the same state again. | the test of the rebuilt state | tests/test_digital_state.py |
| 6.2 Updates | An update repeats only the last hours, so it takes the same time on day 2 and day 30. | 0.07 s and not 3.6 s on day 30 | docs/live_updates.md |
| 6.3 Example | In 30 days with four faults the twin names the faults in the right order and stays near the truth. | figures/long_run.png, error 0.13 to 0.25 degC, one run | docs/evaluation_B.md, section 5 |

## 7. Honest evaluation (1.5 pages)

| paragraph | claim in one sentence | number or figure | source |
|---|---|---|---|
| 7.1 Too good | A result on data from the same model is too good, so the main number of the report comes from racks with three unknown effects. | 0.14 and not 0.06 degC, figures/evaluation_healthy.png | docs/evaluation_B.md |
| 7.2 Limit | When the rack differs twice as much, the twin still estimates well but its alarms are useless. | 0.23 degC, alarms on 200 of 200 healthy racks | docs/false_alarms.md |
| 7.3 Sensors | The twin is worth it for ordinary sensors, not for very good ones and not for very slow ones. | loses below 0.1 degC of noise, cliff between 90 and 120 s, figures/sensitivity.png | docs/sensitivity.md |
| 7.4 Two faults | The twin seldom names a wrong cause, but with two faults it often knows only half of the truth, and errors that cancel each other are invisible. | 3 wrong causes in 990 runs, no alarm in 59 of 60 cancelling pairs | docs/evaluation_B.md, section 6 |
| 7.5 New load | In a rack that differs from the model a new load looks like a fault, so the calibration needs days with different loads. | 30 % load: alarm in 30 of 30 healthy racks, no wrong cause | docs/evaluation_B.md, section 7 |
| 7.6 Second look | A second, independent program gives the same filter, so the result does not hang on one coding error. | difference 3e-14 degC on the same inputs | outside the repository, ask B |

## 8. What is missing (half a page)

| paragraph | claim in one sentence | number or figure | source |
|---|---|---|---|
| 8.1 Real data | Nothing here has been tested on a real rack, and this is the first thing to do. | | docs/coverage_B.md |
| 8.2 Known holes | A thermometer that is wrong from day 1 is invisible, and a replaced power meter is never used again. | day 23 in figures/long_run.png | docs/evaluation_B.md, section 5 |
| 8.3 Witnesses | Asking the independent sensors all the time, and not only after an alarm, would show errors that cancel each other. | | docs/evaluation_B.md, section 6 |
| 8.4 Next | A learned correction on top of the physics is planned in the project sheet and not done. | | decision of the team |

## Before you write

- One paragraph, one claim. If a sentence has no number, figure or source, take it out or mark it as our assumption.
- Say "synthetic" in the caption of every figure.
- For 5 of the 12 sources we have read the abstract, for 7 only the record. Read [kritzinger2018] before you quote it.
