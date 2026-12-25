# Derivations for module B

Every formula of the data pipeline and the digital state, from the heat balance to the line of code. Line numbers point to
this version of the code. The worked examples use the assumed rack: C = 200 000 J/K, m = 1.4906 kg/s at the nominal fan speed,
c_a = 1006.3 J/(kg K), dt = 10 s, day load Q = 15 000 W, night load 6 000 W, inlet air T_s = 22 degC.

## 1. Heat balance of a rack

The heat stored in the rack is C T. It grows by the electric power Q and falls by the heat that the air carries away:

    C dT/dt = Q - m c_a (T - T_s)                                            (1)

- Units: J/K * K/s = W on the left. W - (kg/s) * J/(kg K) * K = W on the right.
- Code: `model/room_dynamics.py:9` (part A, used and not changed by part B).
- Steady state, dT/dt = 0: T = T_s + Q / (m c_a). By hand: m c_a = 1.4906 * 1006.3 = 1500 W/K, so 15 000 / 1500 = 10 degC and
  T = 32 degC. At night 6 000 / 1500 = 4 degC and T = 26 degC.
- Time constant: write (1) for the distance x from the steady state, dx/dt = -(m c_a / C) x, so x falls as exp(-t / tau) with
  tau = C / (m c_a) = 200 000 / 1500 = 133 s. Units: (J/K) / (W/K) = s.

## 2. One step of the model

Euler: replace dT/dt by (T_next - T) / dt.

    T_next = T + dt/C (Q - m c_a (T - T_s)) = a T + (1 - a) (T_s + Q / (m c_a)),   a = 1 - dt m c_a / C      (2)

- a has no unit: s * W/K / (J/K) = 1. By hand: a = 1 - 10 * 1500 / 200 000 = 0.925.
- An error of T becomes a times smaller in every step. The step is stable while |a| < 1, so dt < 2 tau = 267 s.
- After 1 h (360 steps) an old error is 0.925^360 = 6e-13 times as large. That is why estimation/live.py can throw old rows away.
- Code: `estimation/kalman.py:34`, `estimation/kalman.py:27`.

## 3. How uncertain the prediction is

The inputs are measured, so they are wrong by dQ, dm and dT_s. To first order the right side of (1) is then wrong by

    dB = dQ - c_a (T - T_s) dm + m c_a dT_s                                  (3)

The three errors come from different sensors, so their variances add, with the factors squared:

    var(B) = var(Q) + (c_a (T - T_s))^2 var(m) + (m c_a)^2 var(T_s)          [W^2]
    P_next = a^2 P + (dt / C)^2 var(B)                                       [degC^2]      (4)

- Code: `estimation/kalman.py:29` and `estimation/kalman.py:35`.
- By hand, day load: heat 3 % of 15 000 W gives 450^2 = 202 500. Flow 1 % of 1.4906 kg/s gives (1006.3 * 10 * 0.0149)^2 = 22 500.
  Inlet 0.2 degC gives (1500 * 0.2)^2 = 90 000. Sum 315 000 W^2. Times (10 / 200 000)^2 this is 0.00079 degC^2, 0.028 degC per step.

A sensor that sends every 30 s repeats one reading for three steps, and with it the same error e. After n steps the sum of the
errors is n e with the variance n^2 e^2. One step more adds (n + 1)^2 - n^2 = 2 n + 1 variances, so a reading that is `age` steps
old counts 2 age + 1 times. After 13 steps (tau) the rack forgets, so the factor stops there.
Code: `estimation/inputs.py:104`.

## 4. The correction with the thermometer

Two independent opinions about one temperature: the prediction T with variance P, the reading y with variance r = 0.5^2 = 0.25.
Take a weighted mean T' = (1 - K) T + K y. Its variance is (1 - K)^2 P + K^2 r. The derivative with respect to K is zero for

    K = P / (P + r),   T' = T + K (y - T),   P' = (1 - K) P                  (5)

- K has no unit. P = 0 (sure of the model) gives K = 0, a very large P gives K = 1.
- Code: `estimation/kalman.py:43`, `estimation/kalman.py:44`.
- The difference y - T is cut to 3 sqrt(P + r), so an error code of 85 degC moves the estimate like a reading 3 standard deviations
  away and not more: `estimation/kalman.py:42`. This is our choice, it is not in Kalman (1960).

One step by hand, T = 31.5, P = 0.02, y = 32.4 degC:

| step | calculation | result |
|---|---|---|
| balance | 15 000 - 1500 * (31.5 - 22) | 750 W |
| predict T | 31.5 + 10 / 200 000 * 750 | 31.5375 degC |
| predict P | 0.925^2 * 0.02 + 0.00079 | 0.0179 degC^2 |
| gain | 0.0179 / (0.0179 + 0.25) | 0.067 |
| correct T | 31.5375 + 0.067 * (32.4 - 31.5375) | 31.595 degC |
| correct P | (1 - 0.067) * 0.0179 | 0.0167 degC^2 |

Repeated many times, P settles where (4) and (5) cancel: K = 0.019, sqrt(P) = 0.07 degC (at 6 kW K = 0.008).
The thermometer alone has 0.5 degC.

## 5. Calibration on day 1

Model (2) runs alone from T_0 through the measured inputs of the day. We look for the values p = (T_0, m, b, C) for which it is
closest to the thermometer:

    minimize  sum rho( (T_model(k; p) + b - y_k) / 0.5 )  +  rho( b / 0.5 )                                    (6)

- Every term has no unit: degC / degC.
- rho(z) = 2 (sqrt(1 + z^2) - 1), called soft_l1: like z^2 for small errors, like 2 |z| for large ones, so a wild reading counts less.
- b is the constant difference between the inlet sensor and the thermometer. Equation (1) contains only T - T_s, so an inlet that is
  warmer by b makes the whole solution warmer by b. That is why b is simply added: `estimation/calibrate.py:100`.
- Which value is visible in what: m in the steady temperature, C only in the speed of the change after a load step. By hand: right
  after the evening step (15 to 6 kW) the slope is -9000 / 200 000 = -0.045 degC/s, with C 10 % larger it is -0.041. With constant load
  C is invisible.
- Error of C: with J the derivatives of the residuals, the covariance of p is about (J^T J)^-1. Its last diagonal element, square
  root, divided by C, is heat_capacitance_error: `estimation/calibrate.py:111`. On one synthetic day it is about 6 %.

Smoothing. The power meter has 3 % noise and the least squares takes it as if it were exact, which pulls C up. So every input is
replaced by the mean of the 15 min before or after it, whichever has the smaller variance. A mean over both sides would round off the
load step, the only moment that shows C. Code: `estimation/calibrate.py:52`.

## 6. The alarm

    d = median over 90 min of (y - T'),   alarm when |d| > 0.25 degC                                         (7)

- Noise of a median of n independent normal readings: 1.25 * sigma / sqrt(n). With 540 rows, 5 % of them missing:
  1.25 * 0.5 / sqrt(513) = 0.028 degC, so the limit is 9 standard deviations of the noise. It is not there because of the noise, but
  because no real rack follows the model exactly, see docs/false_alarms.md.
- What a fault does: with the flow m (1 - x) the steady rise is Q / (m c_a (1 - x)), so it grows by 10 degC * x / (1 - x) at day load.
  By hand, x = 5 %: 10 * 0.05 / 0.95 = 0.53 degC.
- The filter follows the thermometer a little, so d is smaller. In the steady state the estimate moves by the share
  K / (1 - a (1 - K)) = 0.019 / (1 - 0.925 * 0.981) = 0.2 of the difference. Measured: d is 0.82 of it, 0.43 degC for x = 5 %.
- Smallest loss of air that we see: 10 * x / (1 - x) * 0.82 = 0.25 gives x = 3 %. At night 4 instead of 10 degC gives 7 %. Measured: 3 % and
  6 % (12 of 12 seeds).
- Code: `estimation/drift.py:35`, `estimation/drift.py:43`.

## 7. Why one balance cannot name the cause

Multiply the heat by s in (1) and divide by s:

    (C / s) dT/dt = Q - (m / s) c_a (T - T_s)                                                                (8)

So "10 % more heat than the meter says" and "10 % less air and 10 % smaller C" are the same equation, and in the steady state the change of
C does not even show. In the same way a warmer inlet and a thermometer that reads too much both add a constant. The filter alone can
never decide, more data do not help. Other sensors have to: the flow meter, the supply air and the thermometer in a server.
For every cause c and witness w the twin counts

    D(c) = sum over w of min( ((seen_w - predicted_w(c)) / sigma_w)^2, 9 )                                    (9)

- No unit. sigma: 1 % for the flow, 0.15 degC for the inlet, 0.3 degC for the server.
- The smallest D wins if the second one is larger by at least 4, that is two standard deviations of one witness. Otherwise the answer
  is "cannot tell". The limit 9 stops one strange witness from deciding alone.
- By hand, air flow -10 %, the flow meter shows -10 %, the others show nothing special. Cause "air flow": 0 + 0 + 0 = 0. Cause "inlet
  sensor": the flow meter is 10 deviations away, 100 is cut to 9, and an inlet sensor wrong by 1.1 degC should differ from the supply
  air by 7 deviations, 54 is cut to 9. Already 18 against 0.
- A wrong thermometer leaves no trace on any witness, and a wrong model does not either. So this cause wins only with an error of at least 0.5 degC.
  Hidden heat of 0.5 kW alone gives 500 / (1.49 * 1006) = 0.33 degC when the calibration has not seen this load.
- Code: `estimation/diagnosis.py:120`, `estimation/diagnosis.py:122`.

How the margin says "I do not know". Let d be the median of y - T' over the last 30 min and b the known error of the thermometer:

    std_out = sqrt( std^2 + (d - b)^2 )

- Thermometer in use or cause unknown: b = 0, so the margin covers both the thermometer and the model.
- Thermometer dropped because it is wrong by b: as long as d stays at b, nothing is added. By hand: b = 1 degC, then the filter gets
  clogged, the truth rises by 1.1 degC, d = 2.1 and the margin is 2 * 1.1 = 2.2 degC around an error of 1.1 degC.
- It fails when the second fault moves d back to 0: then both errors cancel each other.
- Code: `estimation/digital_state.py:127`.

## 8. The thermometer in a server as a second power meter

    T_server = T_s + b_s + R Q (m / m_nominal)^(-n)                                                           (10)

- R in degC/W. More air cools a server better, but less than in proportion, 0 < n < 1.
- Solved for the heat: Q = (T_server - T_s - b_s) / (R (m / m_nominal)^(-n)). By hand, R = 24 degC / 15 000 W = 0.0016 degC/W, a server at
  46 degC, nominal air: (46 - 22) / 0.0016 = 15 000 W.
- Code: `estimation/server.py:43`, `estimation/server.py:44`.

## 9. Racks that warm each other

    T_s,i = T_supply + b_i + sum over j of K_ij (T_j - T_supply)                                              (11)

- K_ij has no unit: the share of the temperature rise of rack j that arrives at the inlet of rack i.
- (11) is linear in b_i and K_ij, so means over 10 min of day 1 go into ordinary least squares: with one row (rises, 1) per block in A,
  x = (A^T A)^-1 A^T y. The error of x is sigma^2 (A^T A)^-1.
- Neighbouring blocks have similar errors (correlation rho), so they are worth less than independent ones. For a slow disturbance
  the variance grows by (1 + rho) / (1 - rho). By hand, rho = 0.5: 3 times.
- There must be more blocks than unknowns: 24 h give 144 blocks, so at most 142 racks can be fitted together.
- Code: `estimation/coupling.py:47`, `estimation/coupling.py:53`.

## 10. The delay of the thermometer

The power meter shows a load step at once, the thermometer d seconds too late:

    y(t) = T_model(t - d) + b + noise                                                                       (12)

d is a fifth value in (6). d moves the curve, C changes its shape. Both make the temperature react later: 10 s of ignored delay look like
about 8 % more C. Code: `estimation/delays.py:88`.

How exact can it be? By hand: after a step of 9 kW the temperature changes by 0.045 degC/s at first, and by 0.37 times that after tau.
One reading with 0.5 degC noise places the curve to 0.5 / 0.045 = 11 s. The step is visible for about tau / 2 = 67 s, 7 readings, so
one step gives 11 / sqrt(7) = 4 s if everything else is known. C is not known, so it is worse: 5 to 10 s after one day.
Measured values are in docs/time_sync.md.

## 11. The confidence interval of a share

12 false alarms in 30 racks are a share p = 0.4. Wilson (1927) asks which true shares would make this result normal (within
z = 1.96 standard deviations), which gives

    (p + z^2/2n  +-  z sqrt( p (1 - p) / n + z^2 / 4n^2 )) / (1 + z^2/n)                                      (13)

By hand for 12 of 30: z^2 = 3.84, centre (0.4 + 0.064) / 1.128 = 0.411, half width 1.96 * sqrt(0.008 + 0.0011) / 1.128 = 0.165,
so 25 % to 58 %. For 0 of 200 the formula gives 0 to 1.9 %: "no false alarm" does not mean "never".
Code: `scripts/compare_detectors.py:198`.
