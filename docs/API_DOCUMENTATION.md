# REST interface

Base address: http://localhost:8000/api/v1. Interactive documentation is served at /docs; machine-readable schemas are at /openapi.json and in openapi.json beside this document. Times use ISO 8601 with UTC offsets. POST bodies use JSON except dataset uploads. Database mutations are transactional. The Server-Timing response header reports handler duration in milliseconds.

Read routes on the local backend are available without a credential. Every administration or ingestion route requires an X-API-Key header. The admin and rover secrets have distinct roles. /logs and model artifact downloads also require the admin key.

| Route relative to /api/v1 | Behavior |
|---|---|
| GET /health, /system/status, /system/config | Database readiness, runtime status, channel contract, limits and timeout. |
| POST /samples | Rover key. Validate a real-source sample and store it, with prediction when eligible. Returns 201. |
| GET /samples, /samples/latest, /samples/{sample_id} | Filtered list, latest match, or exact sample and joined prediction/verification. |
| POST /samples/{sample_id}/verify | Admin. Persist independently supplied condition, verification_method, verified_by and notes. |
| GET /verified | Paginated independently labelled samples. |
| POST /calibrations | Admin. Register per-channel references, sensor identity, integration time and gain. |
| POST /predict | Admin. Validate and evaluate a sample without storing it. A null prediction indicates unavailable model or calibration. |
| GET /predictions, /predictions/latest, /predictions/{prediction_id} | List, inspect latest or retrieve an exact immutable original decision. |
| GET /dashboard/overview, /dashboard/trends, /dashboard/spectral-analysis, /dashboard/zone-summary | Filtered sample and plant counts, UTC-day trend, within-unit spectral means and zone aggregates. |
| GET /map/points, /map/zones, /map/geojson | Located samples, all zone aggregates and GeoJSON FeatureCollection with [longitude, latitude] order. |
| GET /threshold/current, /threshold/history, /threshold/metrics | Current source/model decision state, full learning history, latest batch evidence. |
| POST /threshold/config | Admin. Write source-specific Learn configuration. Initial value is locked after first prediction. |
| POST /threshold/optimize | Admin. Score verified eligible plants and persist a proposal or rejected attempt. |
| POST /threshold/validate | Admin. Query threshold_id, source, and apply flag. Independent holdout gate also runs before activation. Stale model, settings or base version invalidates the request. |
| POST /threshold/rollback | Admin. Append a rollback for the current model/source, preserving previous decisions. |
| POST /simulation/generate, /simulation/start, /simulation/stop | Admin. Run a batch, start the background timer or stop it. Generate reports stored, invalid and disconnected counts. |
| GET /simulation/status | Last timer session configuration, timestamps and status. |
| DELETE /simulation/reset?confirm=true | Admin. Explicitly stop the simulator and remove only simulated samples and threshold state. |
| POST /datasets/upload | Admin. Multipart file, plant and label fields. Returns validated dataset ID, row count, mapping and missing-value analysis. |
| GET /datasets | List normalized dataset metadata. |
| POST /datasets/{id}/predict | Admin. Apply active dataset model, record labels and preserve measured wavelengths. Repeated imports skip known IDs. |
| POST /models/train | Admin. Train three algorithms on the same grouped splits with the supplied Train parameters. |
| GET /models, /models/metrics | Registry and measured metrics, curves, feature importance and configuration. |
| POST /models/activate | Admin. Query model_id and optional validate_live. Switching versions resets the applicable decision baseline. |
| GET /models/{id}/export | Admin. Download trusted Joblib bundle with ordered preprocessing pipeline. |
| GET /explain/{sample_id} | Return explanation from the model version that generated the prediction where supported. |
| POST /rover/heartbeat, GET /rover/status | Device key for heartbeat. Retrieve timeout-derived connectivity and optional battery/sensor information. |
| GET /export/samples, /export/predictions, /export/threshold-history | CSV default, format=json optional. |
| GET /export/geojson, /export/project-report | GeoJSON points or downloadable JSON project results with source, counts, model and threshold evidence. |
| GET /logs | Admin. Latest operational events and errors; credentials are excluded. |

## Filters and examples

Lists and dashboard/mapping exports accept source (simulation, dataset or live_rover), field, zone, classification, start, end and search (plant/sample substring). Dates are UTC calendar dates. Lists support limit=1..2000 and offset; defaults are 100 and 0. Threshold history is scoped by source; its rows are model/version events rather than field samples.

```sh
curl "http://localhost:8000/api/v1/dashboard/overview?source=simulation"
curl "http://localhost:8000/api/v1/samples?source=simulation&limit=10&offset=0"
curl -X POST "http://localhost:8000/api/v1/simulation/generate" \
 -H "X-API-Key: $FARM_ADMIN_KEY" -H "Content-Type: application/json" \
 -d '{"count":50,"seed":71,"stress":0.45,"gps_failure":0.1}'
curl -X POST "http://localhost:8000/api/v1/datasets/upload" \
 -H "X-API-Key: $FARM_ADMIN_KEY" -F file=@data/synthetic_training.csv -F plant=plant_id -F label=label
```

Use the schema viewer for exact bounds and required fields. Typical errors are 400 for unconfirmed reset, 401 for missing/wrong role credentials, 404 for unavailable records, 409 for conflicts, 413 for oversized upload, and 422 for validation failure.
