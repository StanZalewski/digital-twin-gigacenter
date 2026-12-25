# Module B against the project sheet

State on 25 December 2026. "Works" means that a test checks it on synthetic data.

## Student B: data pipeline and digital state

| requirement | where | test | state |
|-------------|-------|------|-------|
| ingestion pipeline (CSV / MQTT / REST or offline replay) | data/replay.py, scripts/replay_check.py | tests/test_replay.py | works for CSV and offline replay, no live connection |
| time synchronization | data/sync.py | tests/test_sync.py, test_delays.py | works with known delays. An unknown delay of the thermometer is found from the data (estimation/delays.py), limits in docs/time_sync.md |
| feature store | estimation/features.py, features.csv | tests/test_features.py | works, one CSV file per run and not a database |
| calibration | estimation/calibrate.py, server.py, coupling.py | tests/test_calibrate.py, test_server.py, test_coupling.py | works, needs one day with healthy sensors |
| drift checks | estimation/drift.py, diagnosis.py | tests/test_drift.py, test_diagnosis.py | works, false alarms measured on 200 racks (docs/false_alarms.md) |
| reproducible digital state | estimation/digital_state.py (run_versions) | tests/test_digital_state.py: test_state_can_be_rebuilt_from_the_saved_log | works |
| updates the twin | estimation/live.py (LiveTwin) | tests/test_live.py, tests/test_replay.py | works, an update repeats only the last hours (docs/live_updates.md). "Twin" is the goal: today it is a digital shadow, nothing goes back to the rack (docs/design_decisions_B.md) |
| logs model versions | model_versions.csv, estimation/model_version.py | tests/test_digital_state.py | works, with the time and the reason of every change |

## Joint objective and method

| requirement | where | state |
|-------------|-------|-------|
| data contracts | docs/data_contract.md | works |
| clear API between modules | docs/state_api.md (B to C), docs/data_contract.md (A to B) | B is ready, C does not use it yet |
| shared evaluation protocol | scripts/evaluate.py, docs/evaluation_B.md | proposal of B, to be agreed with A and C |
| validation by time blocks | scripts/evaluate.py: day 1 calibration, day 2 healthy, day 3 fault | works, details in docs/evaluation_B.md |
| residual analysis | residual in features.csv, estimation/drift.py | works |
| controlled failure scenarios | data/faults.py, data/drift.py, data/mismatch.py | works |
| calibrated model package with unit tests | estimation/, tests/ | works |
| one demonstrator (replay + dashboard) | scripts/replay_check.py | replay works, the dashboard belongs to C |
| hybrid model (physics + learning) | | missing: calibration only, no learned part. To be decided by the team |
| Git, notebooks, short design notes | notebooks/part_B.ipynb, docs/design_decisions_B.md, docs/derivations_B.md | works, one notebook |
| data from a real plant | | missing, the sheet allows synthetic data |
