# Smart Farm Intelligence

**AI-Driven Smart Farm Monitoring and Crop Stress Prediction Using a Mobile Spectral Sensing Rover**

NMIT Bengaluru · Electronics and Communication Engineering · 2026–27 · Semester 7, Major Project Phase-2. Guide: Dr. Anupama Sindgi. Team: Rajanagouda Patil (1NT23EC121), Manas (1NT23EC079), Lohith G (1NT23EC074).

## Run on your laptop

Extract the entire archive. Install 64-bit Python 3.12 with pip. The first setup downloads dependencies; training and inference run locally on CPU. On macOS, install the OpenMP runtime (Homebrew package `libomp`) if XGBoost reports a missing OpenMP library.

**Windows**, in Command Prompt inside the extracted project:

```bat
setup.bat
start.bat
```

**macOS or Linux**, with Python 3.12 selected as `python3`:

```sh
sh setup.sh
sh start.sh
```

Open **http://localhost:8501**. The REST API is at **http://localhost:8000/api/v1** and Swagger UI is at **http://localhost:8000/docs**. Ctrl+C in the launcher stops both processes. Choose different ports with FARM_API_PORT and FARM_UI_PORT if either is occupied. Only the laptop loopback interface is bound by default. Unix setup and startup were exercised on Linux. The Windows scripts and macOS instructions require verification on those systems.

## Demonstrate the project

1. Open **Overview** in Simulation mode. The supplied database contains 64 synthetic samples and three fitted demonstration models. All cards, charts and exports query the API.
2. Open **Simulation Lab**, choose the sample count, stress prevalence and noise, and generate a batch. Return to Overview to see the updated totals. Try GPS failure at 1.0 to keep spectra while excluding new points from the map.
3. Open **GPS Crop-Stress Mapping** to inspect individual points, route and density layers. Use the zone view offline.
4. Open **Self-Learning Threshold Engine**, run optimization and validate the proposal. Read the reason and before/after confusion matrices. The small initial demo batch can legitimately produce a rejection. Use the slider to illustrate a decision without changing history.
5. Open **ML Model Evaluation → Dataset workspace** to upload measured fractional reflectance, map the plant/label columns, train, and predict. Switch to **Dataset** in the sidebar to view those results.
6. Select **Live rover** to inspect the empty hardware workspace. A connected status requires a recent authenticated heartbeat. See the hardware integration guide before connecting a device.

## Project files

| Path | Contents |
|---|---|
| backend/ | FastAPI routes, Pydantic schemas, persistence, inference, simulation jobs, threshold learning and access controls |
| database/schema.sql | Initial relational design; versioned upgrades run in backend/store.py |
| ml/pipeline.py | Synthetic data, wavelength resampling, preprocessing, feature selection, grouped training and evaluation |
| frontend/ | Twelve Streamlit views, Plotly figures, Folium maps and bundled offline map assets |
| data/ | SQLite demonstration database, labelled synthetic training CSV, three trusted Joblib bundles |
| firmware/ | Telemetry adapter, example payload and preserved manual movement contract |
| tests/ and scripts/ | Pytest scenarios, maintenance, launcher and reproducible Chromium checks |
| docs/ | Academic report, architecture, database design, API contract, operator manual, hardware guide, execution results and screenshots |

## Reproduce verification

```sh
.venv/bin/python -m pytest -q --junitxml=docs/test-results.xml
```

On Windows substitute `.venv\Scripts\python.exe` for `.venv/bin/python`. Tests use a temporary database and generated test credentials. The executed report is in [docs/TEST_REPORT.md](docs/TEST_REPORT.md). Optional browser checks require Playwright and Chromium and perform writes. Run them only against a new temporary FARM_DATA directory. See [docs/USER_MANUAL.md](docs/USER_MANUAL.md).

## Configuration and maintenance

Set environment variables in the process that launches the application; see [.env.example](.env.example). Generated credentials are local files under the data directory, created on first startup and excluded from the distribution. The dashboard obtains the local admin key server-side. Use separate values for FARM_ADMIN_KEY and FARM_ROVER_KEY.

```sh
.venv/bin/python scripts/manage.py backup /path/to/new-backup
.venv/bin/python scripts/manage.py import-model /trusted/path/model.joblib
```

Backups include the SQLite database, CSVs and model bundles. Stop the services, set FARM_DATA to a restored backup directory and restart. Local keys are generated unless supplied through environment variables. Imports use local operator-trusted Joblib files, validate the feature contract and register a new inactive version. Only load files whose provenance you can verify, since deserialization can execute code.

For manual startup in two terminals, run `.venv/bin/python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000` and `.venv/bin/python -m streamlit run frontend/app.py --server.address 127.0.0.1 --server.port 8501` from this directory. Use one backend worker for the in-process scheduler.

See [DEVELOPMENT_PROGRESS.md](DEVELOPMENT_PROGRESS.md) for delivery status and [docs/PROJECT_REPORT.md](docs/PROJECT_REPORT.md) for academic methods and limitations.
