# Storage and migrations

| Relation | Key / use |
|---|---|
| plants | Composite source + plant_id. Crop, first known field/zone and creation time. Each individual observation retains its own field and zone. |
| samples | Unique sample_id. Composite FK to plant. Time, GPS, sensor settings, source, unit, calibration ID, original spectrum, calibrated spectrum, aggregation count and validation status. |
| predictions | Unique prediction_id and sample FK. Immutable original score, class, applied threshold, threshold version, model FK, version and measured inference duration. |
| verified_outcomes | One independently attributed outcome per sample, with method, verifier, UTC timestamp and notes. Unique constraints prevent a second label silently replacing the first. |
| models | Artifact location, feature order, version, provenance, training time, configuration, active flag, explicit live qualification, metric JSON and curve arrays. Preprocessing is serialized in the same fitted pipeline. |
| datasets | UUID maps to a normalized CSV in the data directory. Metadata records filename, size in rows, mapping, wavelength columns and missingness. |
| threshold_history | Source and model version, base version, candidate, approved value, status, objective, group-split counts, candidate curve, frozen validation scores, before/after metrics and decision reason. |
| calibration_records | Dark and white references in AS7265x order, sensor identity, gain, integration time and registration time. |
| rover_status | Latest authenticated heartbeat, status fields and optional measured battery. Connection status derives from last_seen. |
| application_logs | Severity, time, module, bounded operational messages and HTTP error statuses. Credentials are excluded. |
| simulation_sessions | Session ID, configuration, seed, start/stop timestamps and status. Interrupted sessions are marked on restart. |
| settings | Source-specific learning configuration. Dashboard preferences belong to the local Streamlit session. |

All spectra and metric objects use JSON; model tensors live in trusted Joblib bundles. Unknown measurements remain NULL. Indexes support source/field/zone/time ranges and model-specific threshold history. A partial unique index enforces one active model per training source. SQLite foreign keys enforce sample ownership, model and prediction relationships. Sample deletion cascades to predictions and verification.

Schema migrations use PRAGMA user_version. Version 1 initializes the relations, version 2 adds sensor_id and snapshots an existing version 1 database before upgrade. A newer unknown schema stops startup. The migration is transactional. Old rows with an unknown sensor ID retain NULL. The backup command takes a consistent SQLite backup with serialized writes and copies companion artifacts. Restore instructions appear in README.md.

Simulation reset deletes only simulated samples, plant identities and threshold history. Real and uploaded rows are retained. Exported CSV escapes formula-like strings. The writable directory and its backups should be accessible only to authorized local users.
