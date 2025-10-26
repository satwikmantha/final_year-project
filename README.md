# Spatial-Temporal Attack Forecasting Pipeline

A production-ready end-to-end pipeline for forecasting cyber attacks across spatial regions and time periods. This system ingests event logs, preprocesses data, clusters coordinates into regions, aggregates counts by (region, week, attack_type), trains forecasting models, and produces weekly predicted counts and risk tiers.

## 🚀 Features

- **Complete Data Pipeline**: Ingestion → Preprocessing → Clustering → Feature Engineering → Training → Inference
- **Region-Specific Predictions**: Predict attack counts for specific regions per week or month
- **Multiple ML Models**: Poisson GLM, XGBoost, LightGBM, ARIMA with automatic model selection
- **Spatial Clustering**: HDBSCAN/DBSCAN with haversine distance for region identification
- **Risk Tiering**: Automatic risk classification (Low/Medium/High) based on predicted attack counts
- **Comprehensive Evaluation**: MAE, RMSE, Poisson deviance, MASE, risk tier accuracy
- **Monitoring & Drift Detection**: Feature drift detection and model performance monitoring
- **Production Ready**: Docker containerization, SQL schema, monitoring dashboards

## 📁 Project Structure

```
final_year_project/
├── src/                          # Source code modules
│   ├── data_ingest.py           # Data ingestion and validation
│   ├── preprocess.py            # Data cleaning and preprocessing
│   ├── cluster_regions.py       # Spatial clustering
│   ├── aggregate_features.py    # Feature engineering and aggregation
│   ├── train_models.py          # Model training pipeline
│   ├── infer.py                 # Inference and risk tiering
│   ├── region_infer.py          # Region-specific inference
│   └── evaluate.py              # Model evaluation and monitoring
├── config/                       # Configuration files
│   └── params.yaml              # Main configuration
├── sql/                         # Database schema
│   └── schema.sql               # Complete SQL schema
├── artifacts/                   # Output directory
├── main_pipeline.py             # Main pipeline script
├── demo.py                      # Demo script
├── app.py                       # Streamlit dashboard
├── requirements.txt             # Python dependencies
├── Dockerfile                   # Docker configuration
├── docker-compose.yml           # Docker Compose setup
└── README.md                    # This file
```

## 🛠️ Installation

### Option 1: Local Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd final_year_project
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the demo**
   ```bash
   python demo.py
   ```

### Option 2: Docker Installation

1. **Build and run with Docker Compose**
   ```bash
   docker-compose up --build
   ```

2. **Or build and run individual container**
   ```bash
   docker build -t attack-forecasting .
   docker run -v $(pwd)/artifacts:/app/artifacts attack-forecasting
   ```

## 🚀 Quick Start

### Run Demo with Sample Data

```bash
python demo.py
```

This will:
1. Generate 5,000 synthetic attack events
2. Process and cluster the data into regions
3. Train multiple forecasting models
4. Generate predictions for next week
5. Create risk tier assignments

## 🎯 Region-Specific Predictions

### Run Region-Focused Demo
```bash
python region_demo.py
```

This will:
1. Generate sample data and process it
2. Create both attack-type and region-level aggregations
3. Train models on attack-type data
4. Generate weekly and monthly predictions for specific regions
5. Create region-focused visualizations and reports

### Command-Line Region Predictions

#### Predict for Specific Regions (Weekly)
```bash
python main_pipeline.py --region-predictions --target-date 2025-02-01 --region-ids "0,1,2" --prediction-period week
```

#### Predict for Specific Regions (Monthly)
```bash
python main_pipeline.py --region-predictions --target-date 2025-02-01 --region-ids "0,1,2" --prediction-period month
```

#### Predict for All Regions
```bash
python main_pipeline.py --region-predictions --target-date 2025-02-01 --prediction-period week
```

### Region Prediction Output

The region predictions generate:
- **Weekly/Monthly Predictions**: `artifacts/region_week_predictions.csv` or `artifacts/region_month_predictions.csv`
- **Region Aggregated Data**: `artifacts/region_aggregated_features.parquet`
- **Region Metadata**: `artifacts/region_feature_metadata.yaml`
- **Visualizations**: `artifacts/region_plots.png`

### Region Prediction Features

- **Region Selection**: Choose specific regions by ID or predict for all regions
- **Time Periods**: Support for both weekly and monthly predictions
- **Risk Assessment**: Each region gets a risk tier (Low/Medium/High)
- **Attack Diversity**: Track attack type diversity per region
- **Historical Context**: Include historical attack patterns and trends
- **Confidence Intervals**: Provide prediction confidence bounds
6. Generate evaluation reports and visualizations

### Run with Your Own Data

```bash
python main_pipeline.py --input-file your_data.csv --target-date 2025-02-01
```

### Run Inference Only

```bash
python main_pipeline.py --target-date 2025-02-01 --inference-only
```

## 📊 Input Data Format

The pipeline expects CSV files with the following columns:

| Column | Type | Description |
|--------|------|-------------|
| `ID` | string | Unique event identifier |
| `Latitude` | float | Latitude in decimal degrees |
| `Longitude` | float | Longitude in decimal degrees |
| `Date` | string | Date in YYYY-MM-DD format |
| `Time` | string | Time in HH:MM:SS format |
| `Cyber Attack Type` | string | Type of cyber attack |
| `IoT Device Type` | string | Type of IoT device |
| `Location Type` | string | Type of location |
| `Population Density (people/km²)` | float | Population density |
| `Elevation (m)` | float | Elevation in meters |
| `Temperature (°C)` | float | Temperature in Celsius |
| `Humidity (%)` | float | Humidity percentage |
| `Rainfall (mm)` | float | Rainfall in millimeters |
| `Air Quality Index (AQI)` | int | Air quality index |
| `Traffic Flow (vehicles/hour)` | int | Traffic flow rate |

## 🔧 Configuration

Edit `config/params.yaml` to customize:

- **Data Processing**: Input file paths, timezone, aggregation units
- **Clustering**: Algorithm selection, parameters, distance metrics
- **Feature Engineering**: Lag periods, rolling windows, cyclical encoding
- **Model Training**: Hyperparameters, validation splits, random seeds
- **Risk Tiering**: Thresholds for Low/Medium/High risk classification
- **Monitoring**: Drift detection thresholds, performance windows

## 📈 Model Performance

The pipeline trains and compares multiple models:

- **Poisson GLM**: Linear model with Poisson distribution
- **XGBoost**: Gradient boosting with Poisson objective
- **LightGBM**: Light gradient boosting machine
- **ARIMA**: Time series model for individual region-attack combinations

**Evaluation Metrics:**
- MAE (Mean Absolute Error)
- RMSE (Root Mean Square Error)
- Poisson Deviance
- MASE (Mean Absolute Scaled Error)
- R-squared
- Risk Tier Accuracy

## 🎯 Outputs

### Predictions CSV
```csv
region_id,region_centroid_lat,region_centroid_lon,iso_week,attack_type,predicted_count,predicted_confidence_interval_lower,predicted_confidence_interval_upper,predicted_attack_rate,risk_tier,model_version,inference_timestamp
```

### Risk Tiers
- **Low**: predicted_count < 5
- **Medium**: 5 ≤ predicted_count < 15  
- **High**: predicted_count ≥ 15

### Artifacts Generated
- `processed_events.parquet` - Cleaned and preprocessed data
- `clustered_events.parquet` - Data with region assignments
- `aggregated_features.parquet` - Feature-engineered aggregated data
- `model_predictions.csv` - Final predictions with risk tiers
- `training_results.yaml` - Model training results and metrics
- `evaluation_report.yaml` - Comprehensive evaluation report
- `inference_report.yaml` - Inference summary and statistics

## 📊 Monitoring & Evaluation

### Feature Drift Detection
- Monitors feature distributions over time
- Alerts when drift exceeds threshold
- Tracks drift percentage and affected features

### Model Performance Monitoring
- Tracks model performance over time
- Monitors risk tier accuracy
- Generates performance recommendations

### SQL Dashboard Queries
```sql
-- High-risk regions
SELECT * FROM high_risk_predictions 
WHERE inference_timestamp >= CURRENT_TIMESTAMP - INTERVAL '7 days'
ORDER BY predicted_count DESC;

-- Model performance summary
SELECT * FROM model_performance_summary
ORDER BY avg_mae ASC;

-- Recent predictions
SELECT * FROM recent_predictions
ORDER BY inference_timestamp DESC;
```

## 🔄 Deployment

### Production Deployment

1. **Database Setup**
   ```bash
   # Create PostgreSQL database
   createdb attack_forecasting
   psql attack_forecasting < sql/schema.sql
   ```

2. **Environment Variables**
   ```bash
   export DATABASE_URL="postgresql://user:pass@localhost:5432/attack_forecasting"
   export REDIS_URL="redis://localhost:6379"
   ```

3. **Scheduled Training**
   ```bash
   # Weekly retraining (cron)
   0 2 * * 1 cd /path/to/project && python main_pipeline.py --target-date $(date +%Y-%m-%d)
   ```

4. **Airflow DAG Example**
   ```python
   from airflow import DAG
   from airflow.operators.bash_operator import BashOperator
   
   dag = DAG('attack_forecasting', schedule_interval='@weekly')
   
   train_task = BashOperator(
       task_id='train_models',
       bash_command='python main_pipeline.py --target-date {{ ds }}',
       dag=dag
   )
   ```

### Docker Deployment

```bash
# Build and deploy
docker-compose up -d

# Scale services
docker-compose up -d --scale app=3

# View logs
docker-compose logs -f app
```

## 📋 API Usage

### Python API

```python
from src.infer import ModelInference

# Initialize inference
inferencer = ModelInference()

# Run inference
predictions_df, report = inferencer.run_inference(df, '2025-02-01')

# Get high-risk regions
high_risk = inferencer.get_high_risk_regions(predictions_df, top_k=10)
```

### Command Line Interface

```bash
# Full pipeline
python main_pipeline.py --input-file data.csv --target-date 2025-02-01

# Inference only
python main_pipeline.py --target-date 2025-02-01 --inference-only

# Custom config
python main_pipeline.py --config custom_config.yaml --target-date 2025-02-01
```

## 🧪 Testing

```bash
# Run demo with sample data
python demo.py

# Test individual components
python -c "from src.data_ingest import DataIngestion; DataIngestion().generate_sample_data(1000)"

# Test model training
python -c "from src.train_models import ModelTrainer; ModelTrainer().train_all_models(df)"
```

## 📚 Documentation

- **Architecture**: See `docs/architecture.md` for detailed system design
- **API Reference**: See `docs/api.md` for complete API documentation
- **Configuration**: See `config/params.yaml` for all configuration options
- **Database Schema**: See `sql/schema.sql` for complete database schema

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🆘 Support

For questions and support:
- Create an issue in the repository
- Check the documentation
- Review the demo script for examples

## 🔮 Future Enhancements

- [ ] Real-time streaming data ingestion
- [ ] Advanced deep learning models (LSTM, Transformer)
- [ ] Interactive web dashboard
- [ ] Multi-region correlation analysis
- [ ] Automated hyperparameter optimization
- [ ] Cloud deployment templates (AWS, GCP, Azure)
- [ ] Real-time alerting system
- [ ] Integration with SIEM systems

---

**Built with ❤️ for cybersecurity professionals**
