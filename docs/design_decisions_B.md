# Design decisions of module B

For every important decision: what else was possible, what we took, what we measured, where the method comes from, and when the
decision would be wrong. All measurements are on synthetic data. The keys in brackets are entries of docs/references.bib, and its
notes say how much of each source we have read.

## 1. One thermal mass per rack

- Options: one mass (one equation), two masses (air and metal apart), a CFD model of the room.
- Choice: one mass with two unknown parameters, C and the air flow.
- Our measurement: when the real rack has two masses, the error on a healthy day grows from 0.06 to 0.09 degC. The thermometer alone
  has 0.50 degC.
- Sources: [erden2015] describe a cooling unit of a data center with one lumped capacitance and find it from the temperatures and
  the air flow, but by switching off the chilled water, which is not possible for us. [vangilder2013] say that the mass of the servers matters for
  short changes of the load. [bacher2011] is where the question "how many masses are enough" comes from, for buildings.
- Wrong when: the first 40 min after a load step matter. There the model is worst, and this was the reason for our false alarms.

## 2. Kalman filter, and not a moving average or the raw thermometer

- Options: raw reading, moving average, Kalman filter, a learned model.
- Choice: a Kalman filter with one state. Inputs are the measured power, the fan speed and the inlet air. Every reading that is more than
  3 standard deviations away is cut (our addition).
- Our measurement: 0.06 degC against 0.50 for the thermometer. During 6 h without a thermometer the error is 0.06 degC.
- Source: [kalman1960]. His filter is optimal for a linear model with known noise. Ours has measured, noisy inputs that repeat for 30 s, so
  "optimal" is not proven here, only measured.
- Wrong when: the power meter is wrong. The calibrated filter without alarms has then a larger error (0.85 degC) than the thermometer.

## 3. Calibration once, by least squares on day 1

- Options: fixed values from a data sheet, C and the air flow as additional states of the filter, least squares on a whole day.
- Choice: least squares on day 1, tested on the days after it. The parameters change only when a new version is written into the log.
- Our measurement: the error falls from 0.41 to 0.06 degC. C is right to about 6 % after one day, because C shows only after a load step.
- Source: least squares is a standard method. [kelly2021] show for another parameter, a time delay, that putting it into the state of a
  recursive filter makes the result biased and overconfident. This is a warning, not a proof for C.
- Wrong when: day 1 is not a healthy day, or the load does not change on day 1.

## 4. Time: when it was measured, not when it arrived

- Options: sort by arrival, subtract known delays, find the delays from the data.
- Choice: subtract the known delays. When the delay of the thermometer is not known, estimation/delays.py finds it from the load steps,
  offline and together with the calibration.
- Our measurement: from one day the found delay is right to ±8.5 s, from 7 days to ±2.9 s (std, 100 racks that obey the model).
  In racks with three unknown effects it is about 11 s too small. Details are in docs/time_sync.md.
- Source: [kelly2021]: a delay must be known or found, and an extended Kalman filter is a poor place to find it. They look at robots with
  cameras and motion sensors, we have one slow temperature.
- Wrong when: the delay changes during the day, or the thermometer itself is slow. A slow thermometer looks like a delay.

## 5. The alarm: a median of 90 min

- Options: median of 30 min (before), median of 90 min, CUSUM [page1954], an unknown heat as a second state [friedland1969].
- Choice: median of 90 min above 0.25 degC, because it can be explained in two sentences and removes 95 of 97 false alarms in 200 healthy racks.
- Our measurement: docs/false_alarms.md. No missed fault in the test, but 15 to 40 min later.
- Against our choice: the unknown heat as a state is faster and has fewer false alarms on racks that are very different from the model.
  [yashchin1993] studies CUSUM on correlated data. Our differences are correlated too, so textbook limits do not hold.
- Wrong when: the load starts at another hour every day (50 of 200 healthy racks raise an alarm) or a fault has to be seen within minutes.

## 6. The cause: sensors that the filter does not use

- Options: always blame the rack, a learned classifier, a comparison with independent sensors.
- Choice: three witnesses (flow meter, supply air with the other racks, thermometer in a server) and the answer "cannot tell".
- Our measurement: the right cause of a lasting fault in 150 of 150 racks that obey the model and in 150 of 150 that do not.
- Source: [wang2024] treat sensor faults of data center cooling with a learned classifier and Bayesian inference. That needs examples of
  faults, and we have none from a real rack. We have read only the record, so this is a pointer and not a comparison.
- Wrong when: two things break in the same rack (docs/evaluation_B.md, section 6). The twin then often names only one of them, and two errors
  that cancel each other raise no alarm at all. Also when the load is new: a healthy rack that differs from the model gets an alarm, mostly with "cannot tell" (section 7). Also when the flow meter does not exist in the real rack.

## 7. One filter per rack

- Options: one large filter for all racks, one small filter per rack.
- Choice: one per rack. A thermometer at the inlet of every rack already measures the warm air of the neighbours.
- Our measurement: every rack has the same error as a single one (`python -m scripts.racks_check`), and the time grows in proportion to the number of racks:
  10 racks 0.56 s, 100 racks 5.5 s for one update (docs/live_updates.md).
- Wrong when: the racks have no inlet thermometers. Then the influence of the neighbours has to be in the filter.

## 8. The live state: repeat the last hours

- Options: calculate everything again at every update, save only the state of the filter, repeat the last 8 h.
- Choice: repeat the last 8 h, because an alarm looks 4 h back. It keeps 32 h when a thermometer has been
  dropped. The functions are the same as for the whole run.
- Our measurement: on day 30 an update takes 0.07 s and not 3.6 s. The live values are equal to the values calculated at the end (difference below 1e-7 degC, tests/test_live.py).
- Wrong when: a sensor sends its data hours later. Such readings are lost for the live state.

## 9. Files, not a database

- Options: a time series database, a feature store product, CSV files.
- Choice: one features.csv and one model_versions.csv per run. The state can be calculated again from the measurements and the version log.
- Our measurement: the test test_state_can_be_rebuilt_from_the_saved_log.
- Wrong when: several people read it while it grows, or hundreds of racks run for months.

## 10. Honest evaluation

- Options: test on data from the same model, test on racks with effects that the twin does not know, real data.
- Choice: both kinds of synthetic racks. Settings are chosen on other random racks than the results. Shares have a Wilson interval [wilson1927].
- Our measurement: 0.06 degC on the same model, 0.14 with three unknown effects, 0.23 when they are twice as large.
- Wrong when: real racks differ in a way that we did not think of. Only real data can show this.

## Is module B a digital twin or a digital shadow?

The names of [kritzinger2018] are usually explained by who carries the data:

| name | data from the real object | decisions back to the object |
|---|---|---|
| digital model | by hand | by hand |
| digital shadow | automatic | by hand |
| digital twin | automatic | automatic |

**Honest answer: module B is built as a digital shadow, and today not even that is proven on a real rack.**

- From the rack to the program: automatic in the code (replay, synchronization, calibration, new versions), but the source is a synthetic
  recording. There is no live connection yet.
- From the program to the rack: nothing. Module B estimates and warns, it changes no fan and no setpoint.
- It becomes a digital twin when a controller uses temp_return_est to set the air flow. The place for this is the PI controller of module
  A, and this is a decision of the whole team.
- There is no single definition: [barbie2024] write that no definition is generally accepted. So in the report we say which one we use.
- The title of the project says "digital twin". It is the name of the goal, and we do not claim that it is reached.

We have read only the record of [kritzinger2018] and the abstract of [barbie2024]. The article of Kritzinger has 7 pages and should be read
before the defense.

## What we searched for

Databases: Crossref and arXiv, 24 and 25 December 2026. Searches (examples): "digital twin shadow classification", "lumped capacitance data
center transient", "CUSUM autocorrelated observations", "temporal calibration Kalman filter delay", "sensor fault diagnosis data center cooling",
"feature store", "concept drift survey".

Rejected: machine tools, helicopters and medical networks with similar titles, learned detectors that need examples of faults, general reviews
of digital twins that give no classification, papers about feature stores (we have two files, not a store for a company).

12 sources are left, 6 of them from our own search (barbie2024, erden2015, kelly2021, vangilder2013, wang2024, yashchin1993). For 5 we have read
the abstract, for 7 only the record.
