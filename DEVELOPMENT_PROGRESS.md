# Implementation progress

| Phase | Implementation and evidence |
|---|---|
| 1. Foundation | Pinned Python environment, local launcher, protected API roles, transactional SQLite initialization, version migration, consistent backups and logs. A clean installation was exercised on Linux. |
| 2. Data and ML | Validated ingestion, separate calibration values, synthetic tomato data, fitted shared preprocessing and three trained grouped-evaluation models. Model import/export and upload workflows executed. |
| 3. Adaptive AI | Independent label storage, rescoring, grouped threshold search and holdout validation, version history, stale-candidate protection, scheduling and rollback. Rejection and approval branches tested. |
| 4. Dashboard | Twelve Streamlit screens use REST data. Browser checks covered navigation, model training, learning controls, export, simulation and mobile layout. |
| 5. Mapping | Interactive Folium clusters, routes, sampled-stress density and zone aggregates. Local map JavaScript assets work when online tiles are unreachable. |
| 6. Integration | Shared simulation and live inference path, seeded demonstration, manual/automatic batch generation, fault injection, example device telemetry adapter and independent hardware connection status. |
| 7. Verification and documentation | Executed Pytest, JUnit evidence, browser results, real screenshots, architecture, operator guide, API contract and academic report. See docs/TEST_REPORT.md. |

Visual testing caught an exception when all approved-threshold values were null in the learning history plot. The plot now uses numeric series including nullable approval values. Desktop inspection also led to smaller metric text, improved sidebar contrast and locally served map dependencies.

The original field dataset, prior training artifacts and physical equipment were not provided. Historical numbers are identified explicitly. Physical acquisition, motor/power tests, sensor characterization, field accuracy, GPS precision, real costs, macOS/Windows execution and board-specific firmware compilation remain unverified.
