# How long one update takes

All data are synthetic. The first version calculated the whole run again at every update. This page says how fast that grows and what
estimation/live.py does instead.

## Measurement

One update after 10 min of new data, one processor core: `python -m scripts.update_time`

| run | everything again [s] | only the last 10 min [s] |
|---|---|---|
| 1 rack, 2 days | 0.36 | 0.06 |
| 1 rack, 7 days | 0.82 | 0.06 |
| 1 rack, 30 days | 3.6 | 0.07 |
| 1 rack, 2 days, alarm that nobody can explain | 0.86 | 0.57 |
| 1 rack, 7 days, the same alarm | 3.1 | 0.15 |
| 1 rack, 30 days, the same alarm | 9.5 | 0.13 |
| 10 racks, 2 days | 3.8 | 0.56 |
| 100 racks, 2 days | 38 | 5.5 |

- Everything again grows with the number of days and of racks. For 1000 racks and 2 days this would be about 380 s, and more than
  600 s from the fifth day on, longer than the 10 min between two updates (extrapolated, not measured).
- The live twin takes the same time on day 2 and on day 30. It grows only with the number of racks: about 55 s for 1000 racks (extrapolated).
- The slowest update is the one 3 days after an alarm that nobody can explain: 2.1 s for this rack, because all questions of these 3 days
  are asked again. After that it falls to 0.13 s.

## What the live twin does

- A rack forgets its past: of an error that is 8 h old nothing is left. So the twin keeps the last 8 h of every rack, repeats the filter on
  them and gives out only the new rows.
- 8 h are needed because an alarm uses 1.5 h of residuals and then checks the witnesses up to 4 h back. While the twin still asks
  about an alarm, it keeps the rows since this alarm too.
- After an alarm that nobody can explain the twin asks again every 3 h, but at most for 3 days.
- When the thermometer is dropped and there are no more questions, only one thing can still change: the thermometer fits again. For this the
  twin keeps 32 h, because the 2 h of agreement have to lie within one day.
- It uses the same functions as the calculation at the end. tests/test_live.py and tests/test_replay.py check that both give the same state
  and the same versions.

## Limits

- A reading that arrives hours late is lost. A row is final after the longest sensor delay of the data contract.
- The influence between the racks is found from day 1 of all racks together. With 100 racks in one table this failed: a block of 10 min
  counts only when every rack has readings in it, and there were fewer than the 101 blocks that 100 unknown columns need. The twin runs on
  without this witness and says so. A hall has to be split into groups of neighbours, which is also what physics suggests.
- One processor core and a table in memory. Reading and writing the files is not in the numbers.
- The state of the live twin itself is not saved. After a restart it has to replay the recording from day 1.
