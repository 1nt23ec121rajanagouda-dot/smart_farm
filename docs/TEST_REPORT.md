# Executed verification report

Pytest started 2026-12-02T06:21:11.243662+00:00. Linux, Python 3.12, pinned dependency environment. Total suite time **39.477 s**.

**38 passed · 0 failed · 0 errors · 1 skipped.**

| Test | Expected behavior / assertion | Actual observation | Duration (s) | Status |
|---|---|---|---:|---|
| TS01 | Backend starts and all project modules compile. | Assertions satisfied | 0.677 | PASS |
| TS02 | Known references yield exact reflectance; SNV is finite on constant inputs. | Assertions satisfied | 0.644 | PASS |
| TS03 | Three models have genuine grouped CV, test curves and disjoint held-out plants. | Assertions satisfied | 0.795 | PASS |
| TS04 | Authenticated heartbeat connects; stale heartbeat disconnects. | Assertions satisfied | 0.635 | PASS |
| TS05 | Documented pin map and stop timeout retained; API exposes no motion route. | Assertions satisfied | 0.632 | PASS |
| TS06 | Physically drive the L298N and observe motor response. | Physical L298N, motor, battery and rover unavailable | 0.000 | SKIPPED |
| TS07 | Receiver retains 18 channels; uncalibrated counts are unclassified. | Assertions satisfied | 0.626 | PASS |
| TS08 | Inference uses continuous probability and stored threshold for classification. | Assertions satisfied | 0.615 | PASS |
| TS09 | GeoJSON uses longitude first and preserves source and zone. | Assertions satisfied | 0.647 | PASS |
| TS10 | Independently supplied verification is retained with human attribution. | Assertions satisfied | 0.641 | PASS |
| TS11 | Candidate sweep evaluates actual historical labels and leaves threshold unchanged. | Assertions satisfied | 1.752 | PASS |
| TS12 | Independent holdout rejects seed-data proposal that trades away precision. | Assertions satisfied | 0.672 | PASS |
| TS13 | Unlabelled or insufficient examples cannot change the decision threshold. | Assertions satisfied | 0.658 | PASS |
| TS14 | Independent process reads persisted approval; new prediction records its version. | Assertions satisfied | 3.825 | PASS |
| TS15 | Device and administrator credentials are independently enforced. | Assertions satisfied | 0.661 | PASS |
| TS16 | First ingestion returns 201 and replay returns 409. | Assertions satisfied | 0.718 | PASS |
| TS17 | Missing GPS fix clears coordinates; no GeoJSON point is created. | Assertions satisfied | 0.705 | PASS |
| TS18 | Backup consistently includes the store and model artifacts. | Assertions satisfied | 2.558 | PASS |
| TS19 | Five generated records increase totals by five; the field filter returns those five. | Assertions satisfied | 0.672 | PASS |
| TS20 | CSV parses to 64 records; reports match database counts and GeoJSON contains points. | Assertions satisfied | 0.835 | PASS |
| TS21 | Automatic timer adds records, then count remains stable after stop. | Assertions satisfied | 2.379 | PASS |
| TS22 | Unconfirmed reset fails; confirmed reset clears simulation and retains a live record. | Assertions satisfied | 0.681 | PASS |
| TS23 | A locally exported Joblib bundle imports as a fourth registered model. | Assertions satisfied | 2.564 | PASS |
| TS24 | Rollback restores 0.50 and preserves the original recorded threshold version. | Assertions satisfied | 1.693 | PASS |
| TS25 | An 18-value model matrix and live qualification of a simulated model are rejected. | Assertions satisfied | 0.704 | PASS |
| TS26 | Equal reference vectors return 422; missing calibration ID returns 404. | Assertions satisfied | 0.656 | PASS |
| TS27 | Unknown records, invalid GPS/time, saturation and missing bands return appropriate errors. | Assertions satisfied | 0.704 | PASS |
| TS28 | Reject invalid CSV, train three models, predict 90 records, retain missing 940 nm and reserve separate learning plants. | Assertions satisfied | 1.200 | PASS |
| TS29 | Disconnected UI reports backend unavailable without an application exception. | Assertions satisfied | 1.053 | PASS |
| TS30 | Store 100/100 batch records, generate one more, retrieve predictions and synchronized aggregate totals. | Assertions satisfied. batch_seconds=0.299, stored=100, single_response_ms=6.216 | 1.040 | PASS |
| test_fault_injection | Missing or invalid channels reject each record; connection loss drops transmissions. | Assertions satisfied | 0.613 | PASS |
| test_periodic_learning | Scheduled batch processes verified labels through the independent validation gate. | Assertions satisfied | 1.690 | PASS |
| test_resampling_and_missing | Band-average nearby wavelengths and reject a missing source value. | Assertions satisfied | 0.654 | PASS |
| test_live_validation_and_source_separation | A field-validated dataset model accepts calibrated live data; label entry is independent. | Assertions satisfied | 1.094 | PASS |
| test_concurrent_duplicate | Two concurrent identical submissions yield one 201 and one 409. | Assertions satisfied | 0.658 | PASS |
| test_filter_pagination | Successive pages have distinct IDs and out-of-scope filters return empty lists. | Assertions satisfied | 0.731 | PASS |
| test_migration_preserves_records | Snapshot version 1 database, add sensor_id, and retain all 64 samples. | Assertions satisfied | 0.628 | PASS |
| test_unlabelled_csv_geolocation | Unlabelled CSV can be scored by a dataset model without generating truth. | Assertions satisfied | 0.998 | PASS |
| test_offline_swagger | Serve Swagger page and JavaScript from the local API. | Assertions satisfied | 0.673 | PASS |

The raw per-case records and any error details are in [test-results.xml](test-results.xml). The test-client dependency emits a deprecation warning about its HTTP adapter. TS4, TS5 and TS7 cover software contracts. Physical ESP32, GPS, AS7265x, power and motion tests remain pending.

## Browser checks

Chromium exercised a running Streamlit frontend and FastAPI backend on a disposable database.

| Interaction | Observed outcome |
|---|---|
| Overview | Seed metrics and zone chart rendered |
| Live Monitoring | Rendered Auto-refresh |
| Spectral Analysis | Rendered Mean spectrum by predicted condition |
| Crop-Stress Predictions | Rendered Inspect prediction |
| GPS Crop-Stress Mapping | Rendered Offline field zones |
| Map zoom | Leaflet control activated |
| Self-Learning Threshold Engine | Rendered Run optimization |
| Learning workflow | Generated candidate and rendered independent validation matrices |
| ML Model Evaluation | Rendered Model version |
| Dataset workspace | Uploaded labelled CSV and trained three models |
| Explainable AI | Rendered Individual prediction |
| Rover Status | Rendered Test backend connection |
| Historical Records and Reports | Rendered Prepare samples export |
| CSV download | Browser received samples.csv |
| Simulation Lab | Rendered Generate samples |
| Settings | Rendered Save preferences |
| Mobile viewport | 390 px wide; no horizontal page overflow |

## Local HTTP benchmark

Stored 100/100 single-sample requests. End-to-end latency was 5.48 ms median, 8.24 ms p95 and 13.25 ms maximum on this host. Identical-input score range was 0.0 across 20 repetitions.

The separate threshold experiment used 200 optimization and 200 validation plants. The complete before/after metrics and confusion matrices are in [benchmark.json](benchmark.json). Run scripts/benchmark.py to repeat with a fresh isolated database.

## Reproduction

Run the pytest command in README.md from the project root. The isolated test fixture creates a fresh store per API scenario. scripts/browser_check.py documents browser prerequisites. After capturing evidence, run python scripts/test_report.py to rebuild this report.
