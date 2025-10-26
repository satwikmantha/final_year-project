-- SQL Schema for Spatial-Temporal Attack Forecasting Pipeline
-- This schema supports storing processed data, model artifacts, and monitoring data

-- Raw events table (input data)
CREATE TABLE IF NOT EXISTS raw_events (
    event_id VARCHAR(50) PRIMARY KEY,
    timestamp TIMESTAMP WITH TIME ZONE NOT NULL,
    latitude DECIMAL(10, 8) NOT NULL,
    longitude DECIMAL(11, 8) NOT NULL,
    attack_type VARCHAR(100) NOT NULL,
    device_id VARCHAR(50),
    location_type VARCHAR(100),
    elevation_m DECIMAL(8, 2),
    population_density DECIMAL(10, 2),
    temperature_c DECIMAL(5, 2),
    humidity_pct DECIMAL(5, 2),
    rainfall_mm DECIMAL(8, 2),
    infrastructure_type VARCHAR(100),
    air_quality_index INTEGER,
    traffic_flow INTEGER,
    public_transport_station VARCHAR(100),
    iot_device_category VARCHAR(100),
    iot_device_type VARCHAR(100),
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Processed events table
CREATE TABLE IF NOT EXISTS processed_events (
    event_id VARCHAR(50) PRIMARY KEY,
    timestamp_utc TIMESTAMP WITH TIME ZONE NOT NULL,
    latitude DECIMAL(10, 8) NOT NULL,
    longitude DECIMAL(11, 8) NOT NULL,
    lat_rad DECIMAL(10, 8) NOT NULL,
    lon_rad DECIMAL(11, 8) NOT NULL,
    attack_type VARCHAR(100) NOT NULL,
    device_id VARCHAR(50),
    location_type VARCHAR(100),
    elevation_m DECIMAL(8, 2),
    population_density DECIMAL(10, 2),
    temperature_c DECIMAL(5, 2),
    humidity_pct DECIMAL(5, 2),
    rainfall_mm DECIMAL(8, 2),
    infrastructure_type VARCHAR(100),
    air_quality_index INTEGER,
    traffic_flow INTEGER,
    public_transport_station VARCHAR(100),
    iot_device_category VARCHAR(100),
    iot_device_type VARCHAR(100),
    -- Temporal features
    year INTEGER NOT NULL,
    week_of_year INTEGER NOT NULL,
    month INTEGER NOT NULL,
    quarter INTEGER NOT NULL,
    day_of_week INTEGER NOT NULL,
    hour INTEGER NOT NULL,
    is_weekend BOOLEAN NOT NULL,
    sin_hour DECIMAL(10, 8),
    cos_hour DECIMAL(10, 8),
    sin_week DECIMAL(10, 8),
    cos_week DECIMAL(10, 8),
    sin_month DECIMAL(10, 8),
    cos_month DECIMAL(10, 8),
    iso_week VARCHAR(10) NOT NULL,
    -- Spatial features
    lat_bin INTEGER,
    lon_bin INTEGER,
    is_outlier BOOLEAN DEFAULT FALSE,
    -- Missing value indicators
    elevation_m_missing BOOLEAN DEFAULT FALSE,
    population_density_missing BOOLEAN DEFAULT FALSE,
    temperature_c_missing BOOLEAN DEFAULT FALSE,
    humidity_pct_missing BOOLEAN DEFAULT FALSE,
    rainfall_mm_missing BOOLEAN DEFAULT FALSE,
    air_quality_index_missing BOOLEAN DEFAULT FALSE,
    traffic_flow_missing BOOLEAN DEFAULT FALSE,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Clustered events table
CREATE TABLE IF NOT EXISTS clustered_events (
    event_id VARCHAR(50) PRIMARY KEY,
    region_id INTEGER NOT NULL,
    timestamp_utc TIMESTAMP WITH TIME ZONE NOT NULL,
    latitude DECIMAL(10, 8) NOT NULL,
    longitude DECIMAL(11, 8) NOT NULL,
    attack_type VARCHAR(100) NOT NULL,
    device_id VARCHAR(50),
    location_type VARCHAR(100),
    elevation_m DECIMAL(8, 2),
    population_density DECIMAL(10, 2),
    temperature_c DECIMAL(5, 2),
    humidity_pct DECIMAL(5, 2),
    rainfall_mm DECIMAL(8, 2),
    infrastructure_type VARCHAR(100),
    air_quality_index INTEGER,
    traffic_flow INTEGER,
    public_transport_station VARCHAR(100),
    iot_device_category VARCHAR(100),
    iot_device_type VARCHAR(100),
    -- Temporal features
    year INTEGER NOT NULL,
    week_of_year INTEGER NOT NULL,
    month INTEGER NOT NULL,
    quarter INTEGER NOT NULL,
    day_of_week INTEGER NOT NULL,
    hour INTEGER NOT NULL,
    is_weekend BOOLEAN NOT NULL,
    sin_hour DECIMAL(10, 8),
    cos_hour DECIMAL(10, 8),
    sin_week DECIMAL(10, 8),
    cos_week DECIMAL(10, 8),
    sin_month DECIMAL(10, 8),
    cos_month DECIMAL(10, 8),
    iso_week VARCHAR(10) NOT NULL,
    -- Spatial features
    lat_bin INTEGER,
    lon_bin INTEGER,
    is_outlier BOOLEAN DEFAULT FALSE,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (event_id) REFERENCES processed_events(event_id)
);

-- Region centroids table
CREATE TABLE IF NOT EXISTS region_centroids (
    region_id INTEGER PRIMARY KEY,
    centroid_lat DECIMAL(10, 8) NOT NULL,
    centroid_lon DECIMAL(11, 8) NOT NULL,
    cluster_size INTEGER NOT NULL,
    lat_std DECIMAL(10, 8),
    lon_std DECIMAL(11, 8),
    lat_min DECIMAL(10, 8) NOT NULL,
    lat_max DECIMAL(10, 8) NOT NULL,
    lon_min DECIMAL(11, 8) NOT NULL,
    lon_max DECIMAL(11, 8) NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Aggregated features table
CREATE TABLE IF NOT EXISTS aggregated_features (
    id SERIAL PRIMARY KEY,
    region_id INTEGER NOT NULL,
    iso_week VARCHAR(10) NOT NULL,
    attack_type VARCHAR(100) NOT NULL,
    attack_count INTEGER NOT NULL,
    avg_lat DECIMAL(10, 8) NOT NULL,
    avg_lon DECIMAL(11, 8) NOT NULL,
    avg_population_density DECIMAL(10, 2),
    avg_elevation DECIMAL(8, 2),
    avg_temperature DECIMAL(5, 2),
    avg_humidity DECIMAL(5, 2),
    avg_rainfall DECIMAL(8, 2),
    avg_aqi INTEGER,
    avg_traffic_flow INTEGER,
    week_start TIMESTAMP WITH TIME ZONE NOT NULL,
    -- Temporal features
    year INTEGER NOT NULL,
    week_of_year INTEGER NOT NULL,
    month INTEGER NOT NULL,
    quarter INTEGER NOT NULL,
    sin_week DECIMAL(10, 8),
    cos_week DECIMAL(10, 8),
    sin_month DECIMAL(10, 8),
    cos_month DECIMAL(10, 8),
    time_index INTEGER NOT NULL,
    -- Lag features
    lag_1 INTEGER,
    lag_2 INTEGER,
    lag_4 INTEGER,
    lag_1_zero BOOLEAN,
    lag_2_zero BOOLEAN,
    lag_4_zero BOOLEAN,
    lag_zero_streak INTEGER,
    -- Rolling features
    rolling_mean_3 DECIMAL(10, 4),
    rolling_std_3 DECIMAL(10, 4),
    rolling_max_3 INTEGER,
    rolling_mean_6 DECIMAL(10, 4),
    rolling_std_6 DECIMAL(10, 4),
    rolling_max_6 INTEGER,
    rolling_mean_12 DECIMAL(10, 4),
    rolling_std_12 DECIMAL(10, 4),
    rolling_max_12 INTEGER,
    previous_week_zero BOOLEAN,
    -- Attack rate features
    attack_rate DECIMAL(10, 6),
    attack_rate_lag_1 DECIMAL(10, 6),
    attack_rate_lag_2 DECIMAL(10, 6),
    attack_rate_lag_4 DECIMAL(10, 6),
    attack_rate_rolling_mean_3 DECIMAL(10, 6),
    attack_rate_rolling_mean_6 DECIMAL(10, 6),
    attack_rate_rolling_mean_12 DECIMAL(10, 6),
    -- External features
    is_holiday_week BOOLEAN DEFAULT FALSE,
    is_major_event_week BOOLEAN DEFAULT FALSE,
    extreme_temperature BOOLEAN DEFAULT FALSE,
    high_rainfall BOOLEAN DEFAULT FALSE,
    poor_air_quality BOOLEAN DEFAULT FALSE,
    high_traffic BOOLEAN DEFAULT FALSE,
    high_population_density BOOLEAN DEFAULT FALSE,
    -- Split indicators
    split_0 BOOLEAN DEFAULT FALSE,
    split_1 BOOLEAN DEFAULT FALSE,
    split_2 BOOLEAN DEFAULT FALSE,
    is_test BOOLEAN DEFAULT FALSE,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (region_id) REFERENCES region_centroids(region_id)
);

-- Model registry table
CREATE TABLE IF NOT EXISTS model_registry (
    model_id SERIAL PRIMARY KEY,
    model_name VARCHAR(100) NOT NULL,
    model_version VARCHAR(50) NOT NULL,
    model_type VARCHAR(50) NOT NULL,
    model_path VARCHAR(500) NOT NULL,
    training_date TIMESTAMP WITH TIME ZONE NOT NULL,
    validation_mae DECIMAL(10, 4),
    validation_rmse DECIMAL(10, 4),
    validation_poisson_deviance DECIMAL(15, 4),
    validation_mase DECIMAL(10, 4),
    validation_r_squared DECIMAL(10, 4),
    is_best_model BOOLEAN DEFAULT FALSE,
    hyperparameters JSONB,
    feature_columns TEXT[],
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Predictions table
CREATE TABLE IF NOT EXISTS predictions (
    prediction_id SERIAL PRIMARY KEY,
    region_id INTEGER NOT NULL,
    region_centroid_lat DECIMAL(10, 8) NOT NULL,
    region_centroid_lon DECIMAL(11, 8) NOT NULL,
    iso_week VARCHAR(10) NOT NULL,
    attack_type VARCHAR(100) NOT NULL,
    predicted_count DECIMAL(10, 4) NOT NULL,
    predicted_confidence_interval_lower DECIMAL(10, 4),
    predicted_confidence_interval_upper DECIMAL(10, 4),
    predicted_attack_rate DECIMAL(10, 6),
    risk_tier VARCHAR(20) NOT NULL,
    model_version VARCHAR(50) NOT NULL,
    inference_timestamp TIMESTAMP WITH TIME ZONE NOT NULL,
    prediction_week TIMESTAMP WITH TIME ZONE NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (region_id) REFERENCES region_centroids(region_id)
);

-- Model performance monitoring table
CREATE TABLE IF NOT EXISTS model_performance (
    performance_id SERIAL PRIMARY KEY,
    model_name VARCHAR(100) NOT NULL,
    model_version VARCHAR(50) NOT NULL,
    evaluation_date TIMESTAMP WITH TIME ZONE NOT NULL,
    test_samples INTEGER NOT NULL,
    mae DECIMAL(10, 4) NOT NULL,
    rmse DECIMAL(10, 4) NOT NULL,
    mape DECIMAL(10, 4),
    poisson_deviance DECIMAL(15, 4) NOT NULL,
    mase DECIMAL(10, 4),
    r_squared DECIMAL(10, 4),
    risk_tier_accuracy DECIMAL(5, 4),
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Feature drift monitoring table
CREATE TABLE IF NOT EXISTS feature_drift (
    drift_id SERIAL PRIMARY KEY,
    drift_detection_date TIMESTAMP WITH TIME ZONE NOT NULL,
    window_size_weeks INTEGER NOT NULL,
    total_features_checked INTEGER NOT NULL,
    features_with_drift INTEGER NOT NULL,
    drift_percentage DECIMAL(5, 2) NOT NULL,
    drift_alert BOOLEAN NOT NULL,
    feature_drift_details JSONB,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Inference monitoring table
CREATE TABLE IF NOT EXISTS inference_monitoring (
    monitoring_id SERIAL PRIMARY KEY,
    inference_timestamp TIMESTAMP WITH TIME ZONE NOT NULL,
    model_version VARCHAR(50) NOT NULL,
    total_predictions INTEGER NOT NULL,
    high_risk_predictions INTEGER NOT NULL,
    medium_risk_predictions INTEGER NOT NULL,
    low_risk_predictions INTEGER NOT NULL,
    avg_predicted_count DECIMAL(10, 4),
    max_predicted_count DECIMAL(10, 4),
    min_predicted_count DECIMAL(10, 4),
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Indexes for performance
CREATE INDEX IF NOT EXISTS idx_raw_events_timestamp ON raw_events(timestamp);
CREATE INDEX IF NOT EXISTS idx_raw_events_location ON raw_events(latitude, longitude);
CREATE INDEX IF NOT EXISTS idx_raw_events_attack_type ON raw_events(attack_type);

CREATE INDEX IF NOT EXISTS idx_processed_events_timestamp ON processed_events(timestamp_utc);
CREATE INDEX IF NOT EXISTS idx_processed_events_location ON processed_events(latitude, longitude);
CREATE INDEX IF NOT EXISTS idx_processed_events_attack_type ON processed_events(attack_type);

CREATE INDEX IF NOT EXISTS idx_clustered_events_region ON clustered_events(region_id);
CREATE INDEX IF NOT EXISTS idx_clustered_events_timestamp ON clustered_events(timestamp_utc);
CREATE INDEX IF NOT EXISTS idx_clustered_events_attack_type ON clustered_events(attack_type);

CREATE INDEX IF NOT EXISTS idx_aggregated_features_region_week ON aggregated_features(region_id, iso_week);
CREATE INDEX IF NOT EXISTS idx_aggregated_features_attack_type ON aggregated_features(attack_type);
CREATE INDEX IF NOT EXISTS idx_aggregated_features_week_start ON aggregated_features(week_start);

CREATE INDEX IF NOT EXISTS idx_predictions_region ON predictions(region_id);
CREATE INDEX IF NOT EXISTS idx_predictions_week ON predictions(iso_week);
CREATE INDEX IF NOT EXISTS idx_predictions_attack_type ON predictions(attack_type);
CREATE INDEX IF NOT EXISTS idx_predictions_risk_tier ON predictions(risk_tier);
CREATE INDEX IF NOT EXISTS idx_predictions_timestamp ON predictions(inference_timestamp);

CREATE INDEX IF NOT EXISTS idx_model_performance_model ON model_performance(model_name, model_version);
CREATE INDEX IF NOT EXISTS idx_model_performance_date ON model_performance(evaluation_date);

-- Views for common queries
CREATE OR REPLACE VIEW high_risk_predictions AS
SELECT 
    p.*,
    rc.centroid_lat,
    rc.centroid_lon,
    rc.cluster_size
FROM predictions p
JOIN region_centroids rc ON p.region_id = rc.region_id
WHERE p.risk_tier = 'High'
ORDER BY p.predicted_count DESC;

CREATE OR REPLACE VIEW model_performance_summary AS
SELECT 
    model_name,
    model_version,
    COUNT(*) as evaluation_count,
    AVG(mae) as avg_mae,
    AVG(rmse) as avg_rmse,
    AVG(poisson_deviance) as avg_poisson_deviance,
    AVG(risk_tier_accuracy) as avg_risk_tier_accuracy,
    MAX(evaluation_date) as last_evaluation
FROM model_performance
GROUP BY model_name, model_version
ORDER BY avg_mae ASC;

CREATE OR REPLACE VIEW recent_predictions AS
SELECT 
    p.*,
    rc.centroid_lat,
    rc.centroid_lon
FROM predictions p
JOIN region_centroids rc ON p.region_id = rc.region_id
WHERE p.inference_timestamp >= CURRENT_TIMESTAMP - INTERVAL '7 days'
ORDER BY p.inference_timestamp DESC;

