# System architecture

```mermaid
flowchart TD
    A["Stationary AS7265x and GPS"] --> B["ESP32 telemetry buffer"]
    B --> C["Authenticated ingestion"]
    D["Synthetic field generator"] --> E["Validation and calibration"]
    C --> E
    F["Uploaded spectra and labels"] --> G["Grouped model training"]
    G --> H["Versioned model registry"]
    E --> I["Inference and threshold decision"]
    H --> I
    I --> J["SQLite records"]
    J --> K["Dashboard and maps"]
    J --> L["Verified historical examples"]
    L --> M["Grouped candidate search"]
    M --> N["Independent validation"]
    N -->|Approved| I
    N -->|Rejected| J
```

A FastAPI lifespan hook creates or migrates the store and starts one periodic worker. Short read transactions return consistent snapshots. Writes use SQLite BEGIN IMMEDIATE through SQLAlchemy's connection pool. The database, artifact files and local credentials are configurable through FARM_DATA. The project starts on loopback.

The three operating modes are explicit query scopes. Dataset imports resample dense wavelength columns before training. Real telemetry always follows the live source path. The simulation generator shares sample validation, inference and database code with ingestion. Each accepted sample, its original prediction and any generator truth commit together. The API also supports stateless prediction without inserting a database record.

Streamlit requests the API from Python. The browser renders Plotly and Leaflet. Local map scripts support offline points and layers, while OpenStreetMap background tiles use a network connection. The offline zone view uses aggregate database records including samples without a GPS fix.

External dependencies include a laptop Python runtime and initial package downloads. Operating the classifier, optimizing thresholds, generating data, viewing zone analytics and persisting results require no commercial account or external model.
