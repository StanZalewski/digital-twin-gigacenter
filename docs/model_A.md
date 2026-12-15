# Model A: one rack

One air-cooled rack modelled as one thermal node:

C * dT_r/dt = Q_IT - m_dot * c_a * (T_r - T_s)

## Parameters (assumptions)

| Parameter         | Value   | Note                           |
|-------------------|---------|--------------------------------|
| Q_IT day (8-20 h) | 15 kW   | assumption                     |
| Q_IT night        | 6 kW    | assumption                     |
| T_s               | 22 degC | assumption                     |
| dT day            | 10 K    | assumption                     |
| C                 | 2e5 J/K | assumption, range 1e5-5e5 J/K  |
| dt                | 10 s    | dt <= tau / 10 for C = 2e5 J/K |

## Hand calculations

| Quantity  | Value                        | Formula                             |
|-----------|------------------------------|-------------------------------------|
| m_dot     | 1.49 kg/s                    | Q_IT,day / (c_a * dT)               |
| T_r day   | 32 degC                      | T_s + dT                            |
| T_r night | 26 degC                      | T_s + Q_IT,night / (m_dot * c_a)    |
| tau       | 67-333 s (133 s for C = 2e5) | C / (m_dot * c_a)                   |
| m_dot_max | 1.86 kg/s                    | 15 kW / (c_a * 8 K), like M_DOT_MAX |