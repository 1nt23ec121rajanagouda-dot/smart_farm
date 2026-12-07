CREATE TABLE plants(data_source TEXT, plant_id TEXT, crop_type TEXT DEFAULT 'Tomato',field_id TEXT,zone_id TEXT,created_at TEXT,PRIMARY KEY(data_source,plant_id));
CREATE TABLE models(model_id TEXT PRIMARY KEY,model_name TEXT,model_version TEXT UNIQUE,model_path TEXT,feature_order TEXT,dataset_source TEXT,training_date TEXT,metrics TEXT,configuration TEXT,active_status INTEGER,live_validated INTEGER DEFAULT 0);
CREATE UNIQUE INDEX active_per_source ON models(dataset_source) WHERE active_status=1;
CREATE TABLE datasets(id TEXT PRIMARY KEY,created_at TEXT,description TEXT);
CREATE TABLE calibration_records(calibration_id TEXT PRIMARY KEY,sensor_id TEXT,dark_reference TEXT,white_reference TEXT,sensor_gain REAL,integration_time REAL,calibration_timestamp TEXT);
CREATE TABLE samples(sample_id TEXT PRIMARY KEY,plant_id TEXT,rover_id TEXT,timestamp TEXT,field_id TEXT,zone_id TEXT,latitude REAL,longitude REAL,gps_fix INTEGER,spectral_data TEXT,calibrated TEXT,measurement_type TEXT,sensor_gain REAL,integration_time_ms REAL,averaged_readings INTEGER,calibration_id TEXT,data_source TEXT,validation_status TEXT,created_at TEXT,FOREIGN KEY(data_source,plant_id) REFERENCES plants(data_source,plant_id));
CREATE INDEX sample_scope ON samples(data_source,field_id,zone_id,timestamp);
CREATE INDEX sample_time ON samples(timestamp);
CREATE TABLE predictions(prediction_id TEXT PRIMARY KEY,sample_id TEXT UNIQUE REFERENCES samples ON DELETE CASCADE,model_id TEXT REFERENCES models,model_version TEXT,stress_score REAL,classification TEXT,threshold_used REAL,threshold_version TEXT,processing_time_ms REAL,created_at TEXT);
CREATE TABLE verified_outcomes(outcome_id TEXT PRIMARY KEY,sample_id TEXT UNIQUE REFERENCES samples ON DELETE CASCADE,plant_id TEXT,verified_condition TEXT,verification_method TEXT,verified_by TEXT,verification_timestamp TEXT,notes TEXT);
CREATE TABLE threshold_history(threshold_id TEXT PRIMARY KEY,model_version TEXT,data_source TEXT,previous_threshold REAL,candidate_threshold REAL,approved_threshold REAL,optimization_metric TEXT,training_record_count INTEGER,validation_record_count INTEGER,before_metrics TEXT,after_metrics TEXT,curve TEXT,update_status TEXT,rejection_reason TEXT,timestamp TEXT,base_version TEXT,validation_data TEXT);
CREATE INDEX threshold_scope ON threshold_history(model_version,data_source,timestamp);
CREATE TABLE rover_status(rover_id TEXT PRIMARY KEY,last_seen TEXT,firmware_version TEXT,sensor_status TEXT,gps_status TEXT,battery_voltage REAL,data_source TEXT);
CREATE TABLE application_logs(log_id INTEGER PRIMARY KEY,timestamp TEXT,severity TEXT,module TEXT,message TEXT);
CREATE TABLE simulation_sessions(session_id TEXT PRIMARY KEY,random_seed INTEGER,configuration TEXT,started_at TEXT,stopped_at TEXT,status TEXT);
CREATE TABLE settings(name TEXT PRIMARY KEY,value TEXT)
