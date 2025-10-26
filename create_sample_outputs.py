"""
Create Sample Outputs for Spatial-Temporal Attack Forecasting Pipeline
Generates sample data and runs the complete pipeline to create demonstration outputs
"""

import os
import sys
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import yaml

# Add src to path
sys.path.append('src')

def create_sample_data():
    """Create a comprehensive sample dataset"""
    print("Creating sample dataset...")
    
    # Set random seed for reproducibility
    np.random.seed(42)
    
    # Generate 10,000 events over 2 years
    n_events = 10000
    start_date = datetime(2023, 1, 1)
    end_date = datetime(2025, 1, 1)
    
    # Generate timestamps
    date_range = pd.date_range(start_date, end_date, freq='H')
    timestamps = np.random.choice(date_range, n_events)
    
    # Generate coordinates (global distribution with some clusters)
    # Create 5 main clusters
    cluster_centers = [
        (40.7128, -74.0060),   # New York
        (51.5074, -0.1278),    # London
        (35.6762, 139.6503),   # Tokyo
        (48.8566, 2.3522),     # Paris
        (-33.8688, 151.2093)   # Sydney
    ]
    
    latitudes = []
    longitudes = []
    
    for i in range(n_events):
        if np.random.random() < 0.7:  # 70% in clusters
            cluster_idx = np.random.randint(0, len(cluster_centers))
            center_lat, center_lon = cluster_centers[cluster_idx]
            lat = np.random.normal(center_lat, 2.0)
            lon = np.random.normal(center_lon, 2.0)
        else:  # 30% random global distribution
            lat = np.random.uniform(-90, 90)
            lon = np.random.uniform(-180, 180)
        
        latitudes.append(lat)
        longitudes.append(lon)
    
    # Attack types with realistic distribution
    attack_types = [
        'Ransomware', 'Phishing', 'Malware', 'DDoS', 'SQL Injection',
        'Cross-Site Scripting (XSS)', 'Session Hijacking', 'Trojan Horse',
        'Social Engineering', 'Man-in-the-Middle', 'Brute Force', 'Botnet'
    ]
    attack_probs = [0.15, 0.20, 0.18, 0.12, 0.08, 0.07, 0.06, 0.05, 0.04, 0.03, 0.01, 0.01]
    
    # IoT Device types
    device_types = [
        'Security Camera', 'Smart Door Lock', 'Voice Assistant', 'Traffic Sensor',
        'Smart Meter', 'Industrial Sensor', 'Medical Device', 'Smart Thermostat',
        'Smart TV', 'Router', 'Smartphone', 'Tablet'
    ]
    
    # Location types
    location_types = [
        'Residential', 'Commercial', 'Industrial', 'Government', 'Healthcare',
        'Education', 'Transportation', 'Critical Infrastructure', 'Public Space'
    ]
    
    # Infrastructure types
    infrastructure_types = [
        'Power Grid', 'Water System', 'Transportation', 'Communication',
        'Healthcare', 'Financial', 'Education', 'Government'
    ]
    
    # Public transport stations
    transport_stations = [
        'Metro Station', 'Bus Stop', 'Train Station', 'Airport', 'None'
    ]
    
    # IoT Device categories
    iot_categories = [
        'Smart Home', 'Industrial IoT', 'Smart City', 'Healthcare IoT',
        'Wearable', 'Automotive IoT', 'Agricultural IoT'
    ]
    
    # Generate data
    data = {
        'ID': [f"EVENT_{i:06d}" for i in range(n_events)],
        'Latitude': latitudes,
        'Longitude': longitudes,
        'Location Type': np.random.choice(location_types, n_events),
        'Elevation (m)': np.random.uniform(0, 5000, n_events),
        'Population Density (people/km²)': np.random.uniform(100, 15000, n_events),
        'Temperature (°C)': np.random.uniform(-30, 50, n_events),
        'Humidity (%)': np.random.uniform(20, 100, n_events),
        'Rainfall (mm)': np.random.exponential(5, n_events),
        'Infrastructure Type': np.random.choice(infrastructure_types, n_events),
        'Air Quality Index (AQI)': np.random.uniform(0, 500, n_events),
        'Traffic Flow (vehicles/hour)': np.random.uniform(0, 15000, n_events),
        'Public Transport Station': np.random.choice(transport_stations, n_events),
        'Cyber Attack Type': np.random.choice(attack_types, n_events, p=attack_probs),
        'IoT Device Category': np.random.choice(iot_categories, n_events),
        'IoT Device Type': np.random.choice(device_types, n_events),
        'Date': [ts.strftime('%Y-%m-%d') for ts in timestamps],
        'Time': [ts.strftime('%H:%M:%S') for ts in timestamps]
    }
    
    df = pd.DataFrame(data)
    
    # Save sample data
    df.to_csv('Location_Intelligence_Cybersecurity_2025_sample.csv', index=False)
    print(f"Sample data saved: {len(df)} events")
    
    return df

def run_pipeline():
    """Run the complete pipeline"""
    print("Running complete pipeline...")
    
    # Import pipeline components
    from data_ingest import DataIngestion
    from preprocess import DataPreprocessor
    from cluster_regions import SpatialClusterer
    from aggregate_features import FeatureAggregator
    from train_models import ModelTrainer
    from infer import ModelInference
    from evaluate import ModelEvaluator
    
    # Step 1: Data Ingestion
    print("Step 1: Data Ingestion")
    ingester = DataIngestion()
    df = ingester.load_data('Location_Intelligence_Cybersecurity_2025_sample.csv')
    
    # Step 2: Preprocessing
    print("Step 2: Data Preprocessing")
    preprocessor = DataPreprocessor()
    df_processed = preprocessor.preprocess_pipeline(df)
    
    # Step 3: Clustering
    print("Step 3: Spatial Clustering")
    clusterer = SpatialClusterer()
    df_clustered, cluster_info = clusterer.cluster_regions(df_processed)
    
    # Step 4: Feature Aggregation
    print("Step 4: Feature Aggregation")
    aggregator = FeatureAggregator()
    df_agg, metadata = aggregator.aggregate_features_pipeline(df_clustered)
    
    # Step 5: Model Training
    print("Step 5: Model Training")
    trainer = ModelTrainer()
    results = trainer.train_all_models(df_agg)
    
    # Step 6: Evaluation
    print("Step 6: Model Evaluation")
    evaluator = ModelEvaluator()
    evaluation_report = evaluator.generate_evaluation_report(df_agg)
    
    # Step 7: Inference
    print("Step 7: Inference")
    target_date = (datetime.now() + timedelta(days=7)).strftime('%Y-%m-%d')
    inferencer = ModelInference()
    predictions_df, inference_report = inferencer.run_inference(df_agg, target_date)
    
    return {
        'predictions': predictions_df,
        'evaluation_report': evaluation_report,
        'inference_report': inference_report,
        'cluster_info': cluster_info
    }

def create_summary_report(results):
    """Create a summary report"""
    print("Creating summary report...")
    
    # Extract key metrics
    predictions = results['predictions']
    eval_report = results['evaluation_report']
    inf_report = results['inference_report']
    cluster_info = results['cluster_info']
    
    # Create summary
    summary = {
        'pipeline_execution': {
            'execution_date': datetime.now().isoformat(),
            'status': 'success'
        },
        'data_summary': {
            'total_events': len(predictions),
            'regions_identified': cluster_info['n_clusters'],
            'noise_points': cluster_info['n_noise'],
            'noise_percentage': cluster_info['noise_ratio']
        },
        'model_performance': eval_report.get('performance_summary', {}),
        'risk_distribution': inf_report.get('risk_distribution', {}),
        'attack_type_distribution': inf_report.get('attack_type_distribution', {}),
        'recommendations': eval_report.get('recommendations', [])
    }
    
    # Save summary
    with open('artifacts/pipeline_summary.yaml', 'w') as f:
        yaml.dump(summary, f, default_flow_style=False)
    
    print("Summary report saved to artifacts/pipeline_summary.yaml")
    
    return summary

def main():
    """Main function"""
    print("=" * 60)
    print("CREATING SAMPLE OUTPUTS FOR ATTACK FORECASTING PIPELINE")
    print("=" * 60)
    
    # Create sample data
    df = create_sample_data()
    
    # Run pipeline
    results = run_pipeline()
    
    # Create summary
    summary = create_summary_report(results)
    
    # Display results
    print("\n" + "=" * 60)
    print("PIPELINE EXECUTION COMPLETE")
    print("=" * 60)
    
    print(f"\nData Summary:")
    print(f"  Total events: {summary['data_summary']['total_events']}")
    print(f"  Regions identified: {summary['data_summary']['regions_identified']}")
    print(f"  Noise points: {summary['data_summary']['noise_points']} ({summary['data_summary']['noise_percentage']:.1%})")
    
    if 'model_performance' in summary and summary['model_performance']:
        print(f"\nModel Performance:")
        print(f"  Best model: {summary['model_performance'].get('best_model', 'N/A')}")
        print(f"  Best MAE: {summary['model_performance'].get('best_model_mae', 'N/A'):.3f}")
    
    print(f"\nRisk Distribution:")
    for tier, count in summary['risk_distribution'].items():
        print(f"  {tier}: {count} regions")
    
    print(f"\nGenerated Files:")
    print("  - Location_Intelligence_Cybersecurity_2025_sample.csv")
    print("  - artifacts/processed_events.parquet")
    print("  - artifacts/clustered_events.parquet")
    print("  - artifacts/aggregated_features.parquet")
    print("  - artifacts/model_predictions.csv")
    print("  - artifacts/training_results.yaml")
    print("  - artifacts/evaluation_report.yaml")
    print("  - artifacts/inference_report.yaml")
    print("  - artifacts/pipeline_summary.yaml")
    
    print(f"\nTo view results:")
    print("  - Predictions: type artifacts\\model_predictions.csv")
    print("  - Summary: type artifacts\\pipeline_summary.yaml")
    
    print(f"\nTo run with your own data:")
    print("  python main_pipeline.py --input-file your_data.csv --target-date 2025-02-01")

if __name__ == "__main__":
    main()

