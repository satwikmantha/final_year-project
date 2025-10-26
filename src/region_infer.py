"""
Region-Specific Inference Module for Spatial-Temporal Attack Forecasting Pipeline
Handles region-level predictions for specific regions per week/month
"""

import pandas as pd
import numpy as np
import yaml
import logging
from typing import Dict, Any, Optional, Tuple, List
import os
import joblib
from datetime import datetime, timedelta
import warnings

warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RegionInference:
    """Handles region-specific inference and predictions"""
    
    def __init__(self, config_path: str = "config/params.yaml"):
        """Initialize with configuration"""
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)
        
        self.risk_config = self.config['risk_tiers']
        self.output_dir = self.config['data']['output_dir']
        
        # Load trained models
        self.models = {}
        self.best_model = None
        self.feature_columns = None
        self.load_models()
    
    def load_models(self):
        """Load trained models from disk"""
        logger.info("Loading trained models for region inference")
        
        model_dir = os.path.join(self.output_dir, 'models')
        results_path = os.path.join(self.output_dir, 'training_results.yaml')
        
        if not os.path.exists(results_path):
            logger.error("No training results found. Please train models first.")
            return
        
        with open(results_path, 'r') as f:
            training_results = yaml.safe_load(f)
        
        self.best_model = training_results['best_model']
        self.feature_columns = training_results['feature_columns']
        
        # Load all models
        for model_name, model_info in training_results['model_metrics'].items():
            model_path = model_info['model_path']
            if os.path.exists(model_path):
                self.models[model_name] = joblib.load(model_path)
                logger.info(f"Loaded {model_name} model")
    
    def get_available_regions(self, df: pd.DataFrame) -> List[Dict[str, Any]]:
        """
        Get list of available regions with their information
        
        Args:
            df: Region aggregated DataFrame
            
        Returns:
            List of region information dictionaries
        """
        regions = df.groupby('region_id').agg({
            'avg_lat': 'first',
            'avg_lon': 'first',
            'total_attack_count': ['sum', 'mean', 'max'],
            'attack_type_diversity': 'mean',
            'most_common_attack_type': lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else 'Unknown'
        }).reset_index()
        
        regions.columns = [
            'region_id', 'latitude', 'longitude', 'total_attacks', 
            'avg_attacks_per_week', 'max_attacks_per_week', 
            'avg_diversity', 'most_common_attack_type'
        ]
        
        return regions.to_dict('records')
    
    def prepare_region_inference_data(self, df: pd.DataFrame, region_id: int, 
                                    target_date: str, prediction_period: str = 'week') -> pd.DataFrame:
        """
        Prepare data for region-specific inference
        
        Args:
            df: Region aggregated DataFrame
            region_id: Target region ID
            target_date: Target date for inference (YYYY-MM-DD)
            prediction_period: 'week' or 'month'
            
        Returns:
            DataFrame prepared for region inference
        """
        logger.info(f"Preparing region {region_id} inference data for {target_date}")
        
        # Convert target date to datetime with timezone
        target_dt = pd.to_datetime(target_date).tz_localize('UTC')
        
        # Filter data for specific region
        region_data = df[df['region_id'] == region_id].copy()
        
        if len(region_data) == 0:
            raise ValueError(f"No data found for region {region_id}")
        
        # Filter data up to target date
        region_data = region_data[region_data['week_start'] <= target_dt].copy()
        
        if len(region_data) == 0:
            raise ValueError(f"No historical data found for region {region_id} before {target_date}")
        
        # Get latest data for prediction
        latest_data = region_data.iloc[-1:].copy()
        
        # Create future period for prediction
        if prediction_period == 'week':
            future_period = target_dt + timedelta(weeks=1)
            period_str = future_period.strftime('%Y-W%U')
        else:  # month
            future_period = target_dt + timedelta(days=30)
            period_str = future_period.strftime('%Y-%m')
        
        latest_data['prediction_period'] = future_period
        latest_data['iso_week'] = period_str
        
        # Update temporal features for prediction period
        latest_data['year'] = future_period.year
        latest_data['week_of_year'] = future_period.isocalendar().week
        latest_data['month'] = future_period.month
        latest_data['quarter'] = future_period.quarter
        
        # Update cyclical encodings
        latest_data['sin_week'] = np.sin(2 * np.pi * latest_data['week_of_year'] / 52)
        latest_data['cos_week'] = np.cos(2 * np.pi * latest_data['week_of_year'] / 52)
        latest_data['sin_month'] = np.sin(2 * np.pi * latest_data['month'] / 12)
        latest_data['cos_month'] = np.cos(2 * np.pi * latest_data['month'] / 12)
        
        # Update time index
        latest_data['time_index'] = latest_data['time_index'] + 1
        
        logger.info(f"Prepared inference data for region {region_id}")
        return latest_data
    
    def predict_region_attacks(self, df_inference: pd.DataFrame) -> Dict[str, Any]:
        """
        Make attack predictions for a specific region
        
        Args:
            df_inference: Prepared region inference data
            
        Returns:
            Dictionary with prediction results
        """
        logger.info("Making region attack predictions")
        
        if self.best_model is None:
            raise ValueError("No trained model available for inference")
        
        # Prepare features
        feature_data = df_inference[self.feature_columns].fillna(0)
        
        # Make predictions
        model = self.models[self.best_model]
        
        if hasattr(model, 'predict'):
            prediction = model.predict(feature_data)[0]
        else:
            # For LightGBM models
            prediction = model.predict(feature_data)[0]
        
        # Ensure non-negative prediction
        prediction = max(prediction, 0)
        
        # Calculate confidence intervals (simplified approach)
        std_dev = np.std(prediction) * 0.1 if hasattr(prediction, '__len__') else prediction * 0.1
        confidence_lower = max(prediction - 1.96 * std_dev, 0)
        confidence_upper = prediction + 1.96 * std_dev
        
        # Calculate attack rate
        eps = 1e-6
        attack_rate = prediction / (df_inference['avg_population_density'].iloc[0] + eps)
        
        # Assign risk tier
        if prediction < self.risk_config['low_threshold']:
            risk_tier = 'Low'
        elif prediction < self.risk_config['medium_threshold']:
            risk_tier = 'Medium'
        else:
            risk_tier = 'High'
        
        # Create prediction result
        prediction_result = {
            'region_id': df_inference['region_id'].iloc[0],
            'region_latitude': df_inference['avg_lat'].iloc[0],
            'region_longitude': df_inference['avg_lon'].iloc[0],
            'prediction_period': df_inference['prediction_period'].iloc[0].isoformat(),
            'predicted_attack_count': float(prediction),
            'predicted_confidence_interval_lower': float(confidence_lower),
            'predicted_confidence_interval_upper': float(confidence_upper),
            'predicted_attack_rate': float(attack_rate),
            'risk_tier': risk_tier,
            'model_version': self.best_model,
            'inference_timestamp': datetime.now().isoformat(),
            'historical_avg_attacks': df_inference['total_attack_count'].iloc[0],
            'attack_type_diversity': df_inference['attack_type_diversity'].iloc[0],
            'most_common_attack_type': df_inference['most_common_attack_type'].iloc[0]
        }
        
        logger.info(f"Generated prediction for region {prediction_result['region_id']}: {prediction:.1f} attacks")
        return prediction_result
    
    def predict_multiple_regions(self, df: pd.DataFrame, region_ids: List[int], 
                               target_date: str, prediction_period: str = 'week') -> List[Dict[str, Any]]:
        """
        Make predictions for multiple regions
        
        Args:
            df: Region aggregated DataFrame
            region_ids: List of region IDs to predict
            target_date: Target date for inference
            prediction_period: 'week' or 'month'
            
        Returns:
            List of prediction results
        """
        logger.info(f"Making predictions for {len(region_ids)} regions")
        
        predictions = []
        
        for region_id in region_ids:
            try:
                # Prepare inference data
                df_inference = self.prepare_region_inference_data(df, region_id, target_date, prediction_period)
                
                # Make prediction
                prediction = self.predict_region_attacks(df_inference)
                predictions.append(prediction)
                
            except Exception as e:
                logger.warning(f"Failed to predict for region {region_id}: {str(e)}")
                continue
        
        logger.info(f"Generated {len(predictions)} predictions")
        return predictions
    
    def get_region_historical_data(self, df: pd.DataFrame, region_id: int, 
                                 weeks_back: int = 12) -> pd.DataFrame:
        """
        Get historical data for a specific region
        
        Args:
            df: Region aggregated DataFrame
            region_id: Target region ID
            weeks_back: Number of weeks to look back
            
        Returns:
            Historical data for the region
        """
        region_data = df[df['region_id'] == region_id].copy()
        
        if len(region_data) == 0:
            return pd.DataFrame()
        
        # Sort by week and get last N weeks
        region_data = region_data.sort_values('week_start')
        region_data = region_data.tail(weeks_back)
        
        return region_data
    
    def generate_region_report(self, predictions: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Generate comprehensive report for region predictions
        
        Args:
            predictions: List of prediction results
            
        Returns:
            Region prediction report
        """
        logger.info("Generating region prediction report")
        
        if not predictions:
            return {'error': 'No predictions available'}
        
        # Calculate summary statistics
        total_predictions = len(predictions)
        high_risk_count = sum(1 for p in predictions if p['risk_tier'] == 'High')
        medium_risk_count = sum(1 for p in predictions if p['risk_tier'] == 'Medium')
        low_risk_count = sum(1 for p in predictions if p['risk_tier'] == 'Low')
        
        # Risk distribution
        risk_distribution = {
            'High': high_risk_count,
            'Medium': medium_risk_count,
            'Low': low_risk_count
        }
        
        # Summary statistics
        predicted_counts = [p['predicted_attack_count'] for p in predictions]
        summary_stats = {
            'total_predictions': total_predictions,
            'high_risk_count': high_risk_count,
            'medium_risk_count': medium_risk_count,
            'low_risk_count': low_risk_count,
            'high_risk_percentage': (high_risk_count / total_predictions) * 100,
            'avg_predicted_count': np.mean(predicted_counts),
            'max_predicted_count': np.max(predicted_counts),
            'min_predicted_count': np.min(predicted_counts),
            'total_predicted_attacks': np.sum(predicted_counts)
        }
        
        # Top risky regions
        top_risky = sorted(predictions, key=lambda x: x['predicted_attack_count'], reverse=True)[:5]
        
        report = {
            'report_timestamp': datetime.now().isoformat(),
            'summary_statistics': summary_stats,
            'risk_distribution': risk_distribution,
            'top_risky_regions': top_risky,
            'predictions': predictions
        }
        
        logger.info("Region prediction report generated")
        return report

if __name__ == "__main__":
    # Example usage
    from data_ingest import DataIngestion
    from preprocess import DataPreprocessor
    from cluster_regions import SpatialClusterer
    from aggregate_features import FeatureAggregator
    from train_models import ModelTrainer
    
    # Load and preprocess data
    ingester = DataIngestion()
    try:
        df = ingester.load_data()
    except FileNotFoundError:
        df = ingester.generate_sample_data(5000)
    
    preprocessor = DataPreprocessor()
    df_processed = preprocessor.preprocess_pipeline(df)
    
    clusterer = SpatialClusterer()
    df_clustered, cluster_info = clusterer.cluster_regions(df_processed)
    
    aggregator = FeatureAggregator()
    df_agg, df_region_agg, metadata = aggregator.aggregate_features_pipeline(df_clustered)
    
    # Train models
    trainer = ModelTrainer()
    results = trainer.train_all_models(df_agg)
    
    # Run region inference
    region_inferencer = RegionInference()
    
    # Get available regions
    regions = region_inferencer.get_available_regions(df_region_agg)
    print(f"Available regions: {len(regions)}")
    
    # Predict for first few regions
    region_ids = [r['region_id'] for r in regions[:5]]
    predictions = region_inferencer.predict_multiple_regions(df_region_agg, region_ids, '2025-02-01')
    
    # Generate report
    report = region_inferencer.generate_region_report(predictions)
    print(f"Generated predictions for {len(predictions)} regions")
    print(f"Risk distribution: {report['risk_distribution']}")

