# Delays of the sensors

All data are synthetic. data/sync.py subtracts the known delay of every sensor. This page says what to do when nobody knows the delay
of the thermometer, and how exact the answer is.

## Which delays matter

Only two sensors have to agree in time: the power meter (the cause) and the return air thermometer (the effect). A constant
delay between them looks like a heavier rack. The other sensors are used as means or medians over 10 min or more.

We checked it: when all the other sensors are 60 s later than we think, the error of C does not change (6.2 % against 6.1 %).

## How the delay is found

estimation/delays.py runs the model through the raw messages and fits five values together: start temperature, air flow, offset, C and
the delay. The delay moves the curve after a load step, C bends it (docs/derivations_B.md, chapter 10). It is an offline step like the
calibration. We did not put the delay into the state of the Kalman filter, because Kelly et al. (2021) show that this makes recursive filters biased
and overconfident.

## How exact it is

`python -m scripts.delay_check` (600 runs, about 12 min on 4 cores): 100 random racks (seeds 5000 to 5099), a true delay between 5 and 60 s, a load that starts
at another hour every day.

| | same model, 1 day | 3 days | 7 days | all three effects, 1 day | 3 days | 7 days |
|---|---|---|---|---|---|---|
| mean error [s] | -0.6 | -2.1 | -1.4 | -10.9 | -11.8 | -10.6 |
| spread of the error, 1 std [s] | 8.5 | 4.5 | 2.9 | 12.6 | 8.4 | 5.9 |
| spread that the fit expects [s] | 6.6 | 3.7 | 2.4 | 7.7 | 4.3 | 2.8 |
| largest error of 100 racks [s] | 24 | 15 | 10 | 57 | 32 | 26 |

What it does to C (root mean square error over the racks):

| delay used | same model, 1 day | 7 days | all three effects, 1 day | 7 days |
|---|---|---|---|---|
| the true one | 6.1 % | 3.0 % | 28 % | 26 % |
| found from the data | 6.8 % | 4.5 % | 32 % | 29 % |
| 20 s from the data contract, but wrong for this rack | 12.6 % | 11.2 % | 36 % | 34 % |

## What this means

- When the rack behaves like the model, one day finds the delay to about 9 s and a week to about 3 s. This is enough: C is almost as good as with the
  true delay, and twice as good as with a wrong one.
- When the rack is different, the result is about 11 s too small, and more days do not repair it. The three effects pull in different
  directions (12 racks, 3 days each): the second thermal mass alone -32 s, the slow thermometer alone +40 s, the hidden heat alone -11 s.
  So the small error of the mixture is luck of our assumptions. The error that the fit reports does not contain this.
- So the function is for a delay that nobody knows. A delay from a data sheet or from the clock of the network is better.
- In the last case C is 26 % wrong even with the true delay. A rack with two masses has no single C that is right. The error of
  the temperature stays small, see docs/evaluation_B.md.
- Not covered: a delay that changes during the day.
