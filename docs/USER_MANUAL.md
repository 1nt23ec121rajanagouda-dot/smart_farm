# Operator manual

## Starting a session

Run setup once, then use the start script for your OS (see README.md). Open http://localhost:8501. The sidebar selects one source for all source-aware screens. Each page displays the current source above its title. On a narrow screen, open the sidebar from the top-left control. Stop both processes with Ctrl+C in the launcher.

![Running dashboard with synthetic observations](screenshots/overview.png)

## Screen guide

| Screen | Operator workflow |
|---|---|
| Overview | Inspect sample count, unique plants, stress prevalence and model latency. Apply date, field, zone and class filters. Latest condition per plant uses its most recent matching observation. Stress percentage uses classified samples as its denominator. |
| Live Monitoring | Toggle automatic refresh. Inspect the last sample's UTC timestamp, condition, spectrum, location and rover status. Missing hardware produces an empty state. |
| Spectral Analysis | Select one or more samples from the latest 500 matching records. Compare spectra within a common unit, calibrated reflectance if present, SNV output and mean curves by predicted class. Prepare the samples CSV for the full selection. |
| Crop-Stress Predictions | Search sample/plant IDs, navigate 50 records per page, inspect the score gauge and threshold. Supply independently determined condition, method, verifier and notes for unverified records. |
| GPS Crop-Stress Mapping | Zoom or expand clusters. Enable sampling route and observed-stress density using the layer control. Inspect zone cards or select a zone. Export GeoJSON for valid fixes. |
| Self-Learning Threshold Engine | Inspect eligible labels and model version. Adjust objective and constraints in Learning settings. Run optimization, validate on held-out plants, then apply a validated candidate. Use rollback to restore its predecessor. |
| ML Model Evaluation | Compare current metrics and curves, inspect training parameters, export a model, activate a version or load a labelled CSV. Historical Phase-1 scores appear on a separate tab. |
| Explainable AI | Inspect selected features and global importance. XGBoost supplies per-sample signed Tree SHAP contributions in log-odds. Random Forest uses optional SHAP when installed; the page reports unavailable explanations. |
| Rover Status | Inspect last heartbeat, last live sample, optional battery and status fields. Test API connectivity and inspect logged failures. Movement is disabled. |
| Historical Records and Reports | Browse paginated samples, predictions, verified outcomes, model runs and threshold history. Prepare and download CSV, JSON, GeoJSON or a structured JSON project report. |
| Simulation Lab | Set batch size (1, 10, 50, 100 or a custom amount), seed, noise, class mix, field dimensions and zones. Generate once or start/stop automatic batches. Failure controls model GPS loss, missing channels, invalid values and dropped transmissions. |
| Settings | Configure API address, optional admin key, chart toolbar, export format, refresh interval, default field and theme. The admin key stays server-side. Session preferences reset when the browser session ends. |

## Working with datasets

Provide a UTF-8 CSV up to 8 MB. For training, include plant ID and a label column using 0/1 or Control/Water-Deficit. For inference-only uploads, leave the label mapping empty. Blank labels remain unverified. Optional timestamp, field_id, zone_id, gps_fix, latitude and longitude columns carry observation metadata. Select their names from the upload preview. Spectral column names may be numeric wavelengths, include nm, or begin with wl_. Supply fractional reflectance in [0,1]. Group IDs must be stable across repeat measurements of the same physical plant. At least 16 independent groups are required, with enough plants of each condition for the splits. If a plant identifier is unavailable the UI records a leakage warning.

The preview displays missing cells. Fix invalid spectral values and missing coverage before fitting. The AS7265x representation uses 17 model inputs; a measured 940 nm channel is retained for display. CSVs with no 940 nm measurement keep that band missing. The uploaded dataset workspace exposes tree depth/count, boosting rate, SVM C, feature count, seed and smoothing. Training is synchronous. When training completes, choose Dataset mode and compare the models. Click **Predict uploaded records** once; replaying the action skips previously ingested IDs. Imported records with no acquisition time or field metadata use the import time and an unassigned zone. They appear in offline zone statistics.

Joblib exports contain the preprocessing pipeline, feature order, split exclusions and metrics. Re-import an operator-trusted bundle with scripts/manage.py. Live qualification requires an explicitly field-validated dataset model and plant-level grouping. A true claim of field validation needs external evidence from actual measurements.

## Mapping and field use

![Running GPS map in simulation mode](screenshots/map.png)

Map tooltips identify the plant, timestamp, score, decision threshold and coordinates. Simulated zone rectangles bound the synthetic observations. Hardware mode uses only reported fixes. If external tiles are unavailable, observations still render against a plain background; the zone grid also works offline. GPS-free spectra remain in the database. Each field/rover route follows timestamp order. Red points and density show sampled stress, with no inference between points.

## Adaptive learning

![Threshold candidate and independent validation interface](screenshots/learning.png)

Choose F2 to give recall greater weight. The engine scores verified records using the current model, excludes its training/final-evaluation plants, and splits by plant for optimization and validation. The candidate chart describes the optimization partition. Confusion matrices use the other partition, ordered Control then Water-Deficit. A rejected proposal leaves the active decision value intact. Activation requires a strictly improved validation objective and the configured precision and accuracy floors. Enabling scheduled learning allows a qualifying independent validation to activate a threshold automatically. Disable it for an entirely manual demonstration. The slider previews a hypothetical decision only.

## Failure handling

| Observation | Action |
|---|---|
| Backend unavailable | Check the runner terminal, Settings API URL and port availability. Retry after the backend health route responds. |
| 401 | Check the server-side admin credential for administration or the separate rover credential for ingestion. |
| 409 | Read the reason. Examples include duplicate sample ID, already running simulator, stale candidate or a second verified outcome. |
| 422 | Check the JSON body, units, all wavelengths, timestamps, calibration settings and the requested configuration range. |
| No live predictions | Inspect the stored validation status. Supply a compatible calibration for raw counts and explicitly qualify a field-validated model. |
| No accepted threshold | Inspect sample counts, class coverage, validation metrics and constraints. Collect more independently labelled plants. |
| No location | Review the reported GPS fix. The manually assigned field/zone still supports local summaries. |

## Browser verification

Install the optional Playwright Python package into the environment used to run scripts/browser_check.py. Install Chromium via Playwright or specify CHROMIUM_PATH. Start the application with FARM_DATA pointing to a disposable directory, then run `python scripts/browser_check.py` from the project root. This check visits every page, uploads the bundled example CSV, generates records, trains models and writes screenshots and a JSON result log. The included screenshots were captured from a running local instance.

![Dashboard in a mobile viewport](screenshots/mobile.png)
