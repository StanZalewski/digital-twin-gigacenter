# Digital twin for a gigacenter

Thermo-energetic digital twin of data center racks: a physical model, a pipeline that keeps it synchronized with sensor data,
and KPIs with what-if scenarios. M2 SAAS student project, Université Evry-Paris-Saclay, team of three.

All data in this repository are synthetic.

## Quick start

Python 3.10 or newer. Run everything from the main folder of the repository.

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
python -m scripts.replay_check
```

The last command replays two days of telemetry of three racks. On day 2 the filter of rack 2 gets clogged, the twin sees it and
changes its model. The results are saved in `data/generated/replay/`.

Use `python -m pytest`, plain `pytest` does not find the modules.

## Modules

```mermaid
flowchart LR
    A[model/<br>A: physical model of a rack] --> G[data/<br>B: synthetic sensors, faults,<br>replay, time synchronization]
    G --> E[estimation/<br>B: calibration, Kalman filter,<br>drift, cause of an alarm]
    A --> E
    E --> F[features.csv<br>model_versions.csv]
    F --> C[C: KPIs, scenarios,<br>dashboard]
```

| part | what it does | state |
|------|--------------|-------|
| A, `model/` | reduced-order thermal and cooling model of one rack with air flow control | works, see docs/model_A.md |
| B, `data/` | generator, sensor faults, replay from a CSV file, time synchronization | works |
| B, `estimation/` | calibration, Kalman filter, drift alarms and their cause, model version log, feature store | works |
| C | KPIs, anomaly score, what-if scenarios and the dashboard | not here yet, input ready: docs/state_api.md |

## What to run

| command | what it shows | time |
|---------|---------------|------|
| `python -m scripts.replay_check` | whole pipeline, saves the files for module C | 15 s |
| `python -m scripts.faults_check` | what the twin does when a sensor or the cooling breaks | 15 s |
| `python -m scripts.racks_check` | racks that warm each other | 20 s |
| `python -m scripts.sync_check` | why sensor delays have to be corrected | 5 s |
| `python -m scripts.kalman_check` | plot of the filter around a load step | 5 s |
| `python -m scripts.evaluate` | error on 30 random racks, saves the tables | 10 min |
| `python -m scripts.compare_detectors` | false alarms of four detectors on 200 racks | 25 min |
| `python -m scripts.delay_check` | how exactly an unknown sensor delay can be found | 12 min |
| `python -m scripts.sensitivity` | how bad the sensors can be before the twin is useless | 5 min |
| `python -m scripts.two_faults` | what the twin says when two things break in one rack | 6 min |
| `python -m scripts.unusual_days` | a healthy rack with a load that the twin has never seen | 45 s |
| `python -m scripts.long_run` | one rack, 30 days, four faults | 30 s |
| `python -m scripts.update_time` | how long one update takes | 5 min |
| `python -m scripts.plot_evaluation` | figures of docs/evaluation_B.md | 5 s |
| `python -m scripts.plot_chapter` | the other figures of the report | 5 s |
| `python -m scripts.rack_control_check` | model A with the PI controller | 5 s |

The long scripts save their tables in `data/generated/`. The figures are drawn from `docs/results/`, the tables of the full runs
that the documents quote. To use a new run in the report, copy its table there first.

## Documents

- docs/data_contract.md: all tables, units and assumptions
- docs/state_api.md: how module C reads the digital state
- docs/evaluation_B.md: how good the twin is, also when the rack does not obey the model
- docs/coverage_B.md: what the project sheet asks from module B and where it is
- docs/design_decisions_B.md: why it is built like this, with the sources in docs/references.bib
- docs/derivations_B.md: every formula of module B with its line of code
- docs/false_alarms.md, docs/time_sync.md, docs/live_updates.md, docs/sensitivity.md: the four weak points and what we measured
- docs/report_B_outline.md: plan of chapter B
- notebooks/part_B.ipynb: the whole path of module B on one page (needs Jupyter, which is not in requirements.txt)
- docs/model_A.md: parameters of the model

## Not done

- Module B is a digital shadow: it measures and warns, but it does not control the rack.
- No live connection (MQTT or REST), telemetry is replayed from a file.
- No test on data from a real data center.
- The influence between racks is an assumption in `data/racks.py`, to be replaced by model A.
- The model has no learned (machine learning) part.
