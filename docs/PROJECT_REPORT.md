# AI-Driven Smart Farm Monitoring and Crop Stress Prediction Using a Mobile Spectral Sensing Rover

**Nitte Meenakshi Institute of Technology, Bengaluru**  
Department of Electronics and Communication Engineering · Academic year 2026–27 · Semester 7 · Major Project Phase-2  
**Guide** Dr. Anupama Sindgi  
**Team** Rajanagouda Patil (1NT23EC121), Manas (1NT23EC079), Lohith G (1NT23EC074)

## 1. Abstract

Smart Farm Intelligence links a mobile sensing rover to a local spectral classification system. The implementation receives AS7265x measurements, records them with plant identifiers and optional coordinates, and makes versioned crop-stress decisions. An independently validated learning stage can adjust the decision threshold while preserving historical predictions. The delivered demonstration uses synthetic spectra, with separate workspaces for uploaded datasets and real hardware. On 64 held-out synthetic plants, measured accuracy ranged from 75.0% to 87.5% across the three fitted algorithms. Physical performance remains to be established.

## 2. Introduction

The project studies water-deficit stress in tomato plants. A portable sensor can sample selected visible and near-infrared wavelengths at multiple field locations. The laptop manages spectral normalization, learning and display, allowing a small microcontroller to focus on acquisition and transport.

## 3. Problem statement

Visible symptoms can be late or ambiguous. Measurements taken at multiple plants must be associated with stable plant identity, field, location and acquisition conditions. A model threshold suitable for one dataset may miss stressed plants in another. Changing the threshold requires evidence beyond the classifier's own decisions.

## 4. Objectives

Acquire spectral and spatial observations, preserve units and calibration provenance, derive sensor-equivalent features, classify observations, visualize sampled locations, and evaluate an adaptive decision rule. The final field study should measure accuracy, sensing consistency, latency and system cost.

## 5. Existing system and limitations

The project specification records prior hyperspectral analysis, SVM/forest/XGBoost development, a manual rover and a standalone threshold prototype. The original high-resolution dataset, previous fitted artifacts and actual AS7265x measurements were unavailable for this implementation. Dense laboratory spectra and the rover's discrete channels require an explicit mapping.

## 6. Proposed system and implementation status

A local FastAPI service owns the database, classifier registry, simulation worker and adaptive learning. Streamlit consumes REST endpoints for monitoring and operator actions. Simulation works immediately. Dataset mode supports model fitting and prediction on uploaded reflectance. Live mode accepts authenticated telemetry and gates inference on both compatible measurements and explicit model qualification.

## 7. Technical background

Reflectance ratios suppress some dependence on illumination intensity when measured under matching conditions. Dark/white calibration gives dimensionless reflectance. Savitzky–Golay filtering uses local polynomial smoothing. Standard Normal Variate transformation centers and scales each sample's spectrum. SVM models a nonlinear decision boundary, a forest aggregates randomized decision trees, and gradient boosting fits trees sequentially. F2 emphasizes recall, with four times as much weight on recall as precision in its harmonic-mean formulation. Historical figures in the project specification are reported separately in section 22.

## 8. Hardware architecture

The planned optical head uses AS7265x, a light shield, a stable mount and reference targets. GPS is NEO-6M class. The existing mechanical design uses four TT motors, L298N and ESP32 with MT3608. The sample transport adapter in firmware/Telemetry.h provides a bounded persistent queue and heartbeat reporting. Motor firmware remains a separate integration. Pin assignments, timing and electrical/bench tasks appear in [HARDWARE_INTEGRATION.md](HARDWARE_INTEGRATION.md).

## 9. Software architecture

The runtime uses Python 3.12, FastAPI, Uvicorn, Pydantic, SQLAlchemy connectivity, SQLite, NumPy/Pandas/SciPy, scikit-learn, XGBoost, Joblib, Streamlit, Folium and Plotly. The frontend and backend have separate processes. CPU-only inference and local data storage support laptop operation. See [ARCHITECTURE.md](ARCHITECTURE.md).

## 10. Data flow

```mermaid
flowchart TD
    A["18-channel observation"] --> B["Validate identifiers, spectrum and GPS"]
    B --> C{"Raw counts?"}
    C -->|Yes| D{"Matching references?"}
    D -->|No| E["Store raw sample awaiting calibration"]
    D -->|Yes| F["Calculate reflectance"]
    C -->|No| G["Check model compatibility"]
    F --> G
    G -->|Qualified| H["Score 17 channels"]
    G -->|Unavailable| I["Store unclassified sample"]
    H --> J["Apply versioned threshold"]
    J --> K["Persist and display decision"]
```

A missing GPS fix clears coordinates and leaves the spectral processing path intact. A rejected invalid measurement has no sample or prediction row. Device retries reuse unique sample IDs.

## 11. Database design

A sample links to its source-specific plant identity. Predictions capture decision-time model and threshold versions. Independent outcomes record method and attribution. Threshold history stores its own validation evidence and never rewrites predictions. Model, calibration, heartbeat, settings, simulation and log records complete the audit trail. See [DATABASE_DESIGN.md](DATABASE_DESIGN.md) and the shipped schema.

## 12. Machine learning methodology

The generator draws a latent stress severity conditioned on the simulated water-treatment class. Green response, red absorption-region response and near-infrared plateau vary with severity, brightness and measurement noise. Class distributions overlap. Synthetic truth is recorded before inference.

The original dataset range in the specification is approximately 347–904 nm. The importer averages measured bands within ±10 nm of each of 17 centers from 410 through 900 nm. Missing coverage or invalid fractional reflectance raises an error. A measured 940 nm channel is retained separately and excluded from every classifier. No extrapolation fills it.

A scikit-learn pipeline optionally smooths using a five-channel degree-two Savitzky–Golay filter, applies per-spectrum SNV, and appends an 810/680 ratio, a normalized difference using those bands and the 705–730 nm slope. Ratio denominators have a small lower bound. SelectKBest fits an ANOVA filter on training rows, then a fitted standardizer and estimator complete the pipeline. The model bundle stores the exact raw feature order and complete preprocessing configuration.

Five stratified group folds form a 60/20/20 split for fitting, threshold-learning reserve and final evaluation. Three-fold grouped cross-validation evaluates the fitting subset. In the demonstration this gives 192 fitting, 64 reserve and 64 final-evaluation plants. The folds are identical across algorithms. Missing plant IDs produce an explicit limitation. A model's recorded training and final-evaluation plant IDs are excluded from future threshold learning.

## 13. Self-Learning Threshold Engine methodology

The source/model baseline is 0.50. The learner retrieves calibrated records with independently supplied condition labels and computes fresh scores using the active model. Simulation uses latent generator labels; unlabelled observations do not enter learning. Both classes must meet minimum counts. Plant groups split the remaining observations into optimization and independent validation partitions.

The default sweep runs from 0.05 through 0.95 at increments of 0.01. Each candidate generates accuracy, precision, recall, F1, F2 and a confusion matrix. The learner enforces precision/accuracy floors and maximum allowed threshold movement, maximizes the selected objective, and resolves ties by distance from the previous decision value. Independent validation requires strict objective improvement as well as both floors. Failure retains the active rule. Validation and application both check the candidate's model, configuration and base version. Scheduling is opt-in, batch-based and subject to the same gate. A rollback creates a new historical event.

## 14. GPS-based mapping

Leaflet/Folium renders valid points, marker clusters, per-field/per-rover timestamp-ordered routes and a density overlay containing observed stressed samples. GeoJSON coordinates use longitude, latitude order. Field/zone aggregates include all identified samples even without a fix. Unique plant counts distinguish repeated samples. Simulated field extents and live measurements are source-scoped. Continuous stress between plants is outside the evidence available here.

## 15. Frontend implementation

The twelve screens cover overview, live telemetry, spectral analysis, predictions, GPS mapping, adaptive learning, ML evaluation, explainability, rover status, historical reports, simulation and settings. Plotly enables interactive comparison. The UI labels source, measurement unit, model version and applied threshold. XGBoost uses native Tree SHAP contributions; forests offer their measured global importance and optional SHAP integration. The [operator manual](USER_MANUAL.md) includes screenshots of the running dashboard.

## 16. Backend implementation

FastAPI validates Pydantic payloads before storing observations. Raw counts without references remain available for later analysis. Reference denominators, sensor identity, nonfinite values, saturation, timestamps and coordinate bounds are checked. Calibration preserves raw counts. SQLite transactions keep sample, outcome and prediction inserts consistent. The background worker advances simulation only while its session remains running and checks opted-in learning schedules independently.

## 17. API documentation

The API exposes data, model, threshold, simulation, map and rover resources under /api/v1. Read calls accept source filters. Device writes and administrative operations have separate keys. Exports include CSV, JSON, GeoJSON and a computed JSON report. See [API_DOCUMENTATION.md](API_DOCUMENTATION.md), the included OpenAPI schema and the interactive local /docs viewer.

## 18. Functional requirements

| Requirements | Delivered path |
|---|---|
| FR1 | Preserved movement interface and separate disabled dashboard integration; physical operation pending. |
| FR2–FR6 | Validated sensor ingestion, raw/calibrated storage, SNV, spectral features and training-only selection. |
| FR7–FR9 | Actual fitted model inference, immutable decision records, GPS and explicit missing-location handling. |
| FR10–FR12 | GPS/zone maps, dashboard views, searchable history and exports. |
| FR13–FR16 | Independent verification, manual and scheduled optimization, validated activation, persistent history and rollback. |
| FR17–FR20 | Synthetic simulation, CSV import and training, authenticated ESP32 interface and comparative evaluation. |

## 19. Non-functional requirements

The master specification sets accuracy targets of at least 80% on original data and 75% on sensor-equivalent features where supported. These targets require evaluation on appropriate real datasets. The software stress target is 95% successful valid records and roughly two seconds per local reading. Queries paginate sample and prediction history, bounded uploads limit dataset size, and atomic writes prevent duplicate ingestion. A laptop instance uses one scheduler process. CPU training and large exports can occupy resources and require deployment sizing before multi-user operation.

## 20. Test scenarios

Pytest covers TS1–TS30 plus additional source-separation, scheduling, CSV, concurrency, resampling, migration and failure cases. TS4, TS5 and TS7 verify software contracts only. TS6 explicitly skips physical motor operation. The separate Chromium workflow verifies real navigation, data mutations, model training, downloads, map controls and mobile rendering. The tested platform was Linux; board, Windows and macOS execution remain separate verification work.

## 21. Executed software results

See [TEST_REPORT.md](TEST_REPORT.md) for each scenario's assertion, observed outcome, duration and status; [test-results.xml](test-results.xml) is the raw Pytest result. In a separate Uvicorn run, 100 consecutive single-sample HTTP simulation requests stored 100 records. Median round-trip time was 5.48 ms, p95 was 8.24 ms, and maximum was 13.25 ms in this environment. Twenty repeats of identical input produced a score range of 0.0. These measurements describe software latency and determinism. Hardware acquisition latency and physical sensing repeatability require field measurements.

## 22. Simulation results and historical references

**New results from the packaged fitted models.** The following metrics use the same 64 held-out synthetic plants. All figures are fractions.

| Model | Accuracy | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| SVM | .8750 | .9000 | .8438 | .8710 | .8544 | .9082 |
| Random Forest | .8438 | .8667 | .8125 | .8387 | .8228 | .8945 |
| XGBoost | .7500 | .7353 | .7813 | .7576 | .7716 | .8359 |

**New threshold experiment.** With a separate 400-plant simulation, seed 778 and stress proportion 0.68, the forest selected 0.19 on 200 optimization plants. The following results use the other 200 plants. The validated change met the configured F2, accuracy and precision constraints.

| Metric | At 0.50 | At 0.19 |
|---|---:|---:|
| Accuracy | 78.50% | 79.00% |
| Precision | 91.15% | 78.66% |
| Recall | 75.74% | 94.85% |
| F2 | 78.39% | 91.10% |
| Missed stress cases | 33 | 7 |
| False stress alerts | 10 | 35 |

This example exposes a practical tradeoff. The revised decision rule caught 26 additional stressed plants and raised 25 additional false alerts. A smaller initial simulation produced a rejected proposal in the automated suite. The shipped baseline stays at 0.50. [Benchmark evidence](benchmark.json)

**Previously reported Phase-1 results** from the master specification were SVM 81.21%, Random Forest 82.55% and XGBoost 82.81% accuracy. **Previously reported standalone simulation** used 240 historical records, 200 test samples and a 0.50 to 0.10 threshold change. Accuracy moved from 72.50% to 85.50%, recall from 45.00% to 76.00%, precision from 100% to 93.83% and F2 from 50.56% to 79.00%. Missed stress cases fell from 55 to 24 and false alerts rose from 0 to 5. These prior experiments are academic references with different data.

## 23. Limitations

The supplied synthetic spectra approximate qualitative behavior. They cannot establish crop physiology, water status, generalization to actual AS7265x devices or farm accuracy. Random group splits address repeated-plant leakage when identities are reliable; a field study also needs independent seasons, conditions and sites. Repeated tuning on similar verification batches can bias operational conclusions. Reserve untouched field-validation plants. Reflectance quality depends on reference integrity, stable illumination, geometry and exposure. Raw GPS can be imprecise at plant spacing.

## 24. Hardware integration requirements

Complete and characterize power delivery. Install the optical and GPS hardware, verify the dark/white reference routine and test stationary acquisition under repeatable lighting. Back up existing motor firmware. Compile and bench-test the telemetry adapter, test loss/recovery, power interruption, stop timeout and unique-ID replay. Measure actual current, latency, repeatability and cost. The local software uses open-source components; a physical BOM total requires verified component prices. Record chassis, motors, driver, regulator, ESP32, spectral sensor, GPS, battery, shield and mounting costs in the final build ledger.

## 25. Conclusion

The application runs the full simulated path from spectra and coordinates to stored classifications, maps, verified outcomes and versioned threshold decisions. Tests demonstrate data separation, local performance, model training, rejected/approved updates and rollback. The evidence supports a software demonstration and preparation for rover integration.

## 26. Future work

Acquire the original hyperspectral tomato dataset and compare grouped results before and after resampling. Collect AS7265x measurements with independent water-treatment records, quantify repeated-measurement variation across gain/exposure conditions and test domain shift across fields. Calibrate decision thresholds on one plant cohort and confirm performance once on a separate untouched field cohort. Compile and validate the ESP32 adapter, characterize GPS repeatability, and document measured energy consumption and actual system cost.
