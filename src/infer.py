"""
Inference Module for Spatial-Temporal Attack Forecasting Pipeline
Handles model inference, risk tiering, and prediction outputs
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

class ModelInference:
    """Handles model inference and risk tiering"""
    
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
        logger.info("Loading trained models")
        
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
    
    def prepare_inference_data(self, df: pd.DataFrame, target_date: str) -> pd.DataFrame:
        """
        Prepare data for inference at a specific date
        
        Args:
            df: Aggregated DataFrame with features
            target_date: Target date for inference (YYYY-MM-DD)
            
        Returns:
            DataFrame prepared for inference
        """
        logger.info(f"Preparing inference data for {target_date}")
        
        # Convert target date to datetime with timezone
        target_dt = pd.to_datetime(target_date).tz_localize('UTC')
        
        # Filter data up to target date
        df_inference = df[df['week_start'] <= target_dt].copy()
        
        # Get latest data for each region-attack combination
        latest_data = df_inference.groupby(['region_id', 'attack_type']).last().reset_index()
        
        # Create future week for prediction
        future_week = target_dt + timedelta(weeks=1)
        latest_data['prediction_week'] = future_week
        latest_data['iso_week'] = future_week.strftime('%Y-W%U')
        
        # Update temporal features for prediction week
        latest_data['year'] = future_week.year
        latest_data['week_of_year'] = future_week.isocalendar().week
        latest_data['month'] = future_week.month
        latest_data['quarter'] = future_week.quarter
        
        # Update cyclical encodings
        latest_data['sin_week'] = np.sin(2 * np.pi * latest_data['week_of_year'] / 52)
        latest_data['cos_week'] = np.cos(2 * np.pi * latest_data['week_of_year'] / 52)
        latest_data['sin_month'] = np.sin(2 * np.pi * latest_data['month'] / 12)
        latest_data['cos_month'] = np.cos(2 * np.pi * latest_data['month'] / 12)
        
        # Update time index
        latest_data['time_index'] = latest_data['time_index'] + 1
        
        logger.info(f"Prepared inference data for {len(latest_data)} region-attack combinations")
        return latest_data
    
    def predict_attacks(self, df_inference: pd.DataFrame) -> pd.DataFrame:
        """
        Make attack predictions using the best model
        
        Args:
            df_inference: Prepared inference data
            
        Returns:
            DataFrame with predictions
        """
        logger.info("Making attack predictions")
        
        if self.best_model is None:
            raise ValueError("No trained model available for inference")
        
        # Prepare features
        feature_data = df_inference[self.feature_columns].fillna(0)
        
        # Make predictions
        model = self.models[self.best_model]
        
        if hasattr(model, 'predict'):
            predictions = model.predict(feature_data)
        else:
            # For LightGBM models
            predictions = model.predict(feature_data)
        
        # Ensure non-negative predictions
        predictions = np.maximum(predictions, 0)
        
        # Create prediction DataFrame
        predictions_df = df_inference[['region_id', 'attack_type', 'avg_lat', 'avg_lon', 'iso_week']].copy()
        predictions_df['predicted_count'] = predictions
        predictions_df['prediction_week'] = df_inference['prediction_week']
        
        # Calculate confidence intervals (simplified approach)
        # In production, use proper uncertainty quantification
        std_dev = np.std(predictions) * 0.1  # Simplified uncertainty
        predictions_df['predicted_confidence_interval_lower'] = np.maximum(predictions - 1.96 * std_dev, 0)
        predictions_df['predicted_confidence_interval_upper'] = predictions + 1.96 * std_dev
        
        # Calculate attack rate
        eps = 1e-6
        predictions_df['predicted_attack_rate'] = predictions / (df_inference['avg_population_density'] + eps)
        
        logger.info(f"Generated predictions for {len(predictions_df)} region-attack combinations")
        return predictions_df
    
    def assign_risk_tiers(self, predictions_df: pd.DataFrame) -> pd.DataFrame:
        """
        Assign risk tiers based on predicted attack counts
        
        Args:
            predictions_df: DataFrame with predictions
            
        Returns:
            DataFrame with risk tiers
        """
        logger.info("Assigning risk tiers")
        
        df_risk = predictions_df.copy()
        
        # Get risk thresholds
        low_threshold = self.risk_config['low_threshold']
        medium_threshold = self.risk_config['medium_threshold']
        
        # Assign risk tiers
        def assign_tier(count):
            if count < low_threshold:
                return 'Low'
            elif count < medium_threshold:
                return 'Medium'
            else:
                return 'High'
        
        df_risk['risk_tier'] = df_risk['predicted_count'].apply(assign_tier)
        
        # Add model metadata
        df_risk['model_version'] = self.best_model
        df_risk['inference_timestamp'] = datetime.now().isoformat()
        
        logger.info("Risk tiers assigned")
        return df_risk
    
    def get_high_risk_regions(self, predictions_df: pd.DataFrame, top_k: int = 10) -> pd.DataFrame:
        """
        Get top-K high-risk regions with explanations
        
        Args:
            predictions_df: DataFrame with predictions and risk tiers
            top_k: Number of top regions to return
            
        Returns:
            DataFrame with top high-risk regions
        """
        logger.info(f"Getting top {top_k} high-risk regions")
        
        # Filter high-risk regions
        high_risk = predictions_df[predictions_df['risk_tier'] == 'High'].copy()
        
        # Sort by predicted count
        high_risk = high_risk.sort_values('predicted_count', ascending=False)
        
        # Get top K
        top_regions = high_risk.head(top_k)
        
        # Add explanation snippets (simplified)
        top_regions['explanation'] = top_regions.apply(
            lambda row: f"Region {row['region_id']} shows high risk for {row['attack_type']} attacks "
                       f"with predicted count of {row['predicted_count']:.1f} and attack rate of {row['predicted_attack_rate']:.3f}",
            axis=1
        )
        
        logger.info(f"Found {len(top_regions)} high-risk regions")
        return top_regions
    
    def generate_inference_report(self, predictions_df: pd.DataFrame) -> Dict[str, Any]:
        """
        Generate comprehensive inference report
        
        Args:
            predictions_df: DataFrame with predictions and risk tiers
            
        Returns:
            Inference report dictionary
        """
        logger.info("Generating inference report")
        
        # Calculate summary statistics
        total_predictions = len(predictions_df)
        high_risk_count = len(predictions_df[predictions_df['risk_tier'] == 'High'])
        medium_risk_count = len(predictions_df[predictions_df['risk_tier'] == 'Medium'])
        low_risk_count = len(predictions_df[predictions_df['risk_tier'] == 'Low'])
        
        # Risk distribution
        risk_distribution = predictions_df['risk_tier'].value_counts().to_dict()
        
        # Attack type distribution
        attack_distribution = predictions_df['attack_type'].value_counts().to_dict()
        
        # Regional distribution
        regional_distribution = predictions_df['region_id'].value_counts().to_dict()
        
        # Summary statistics
        summary_stats = {
            'total_predictions': total_predictions,
            'high_risk_count': high_risk_count,
            'medium_risk_count': medium_risk_count,
            'low_risk_count': low_risk_count,
            'high_risk_percentage': (high_risk_count / total_predictions) * 100,
            'avg_predicted_count': predictions_df['predicted_count'].mean(),
            'max_predicted_count': predictions_df['predicted_count'].max(),
            'min_predicted_count': predictions_df['predicted_count'].min()
        }
        
        report = {
            'inference_timestamp': datetime.now().isoformat(),
            'model_version': self.best_model,
            'summary_statistics': summary_stats,
            'risk_distribution': risk_distribution,
            'attack_type_distribution': attack_distribution,
            'regional_distribution': regional_distribution,
            'prediction_week': predictions_df['prediction_week'].iloc[0].isoformat() if len(predictions_df) > 0 else None
        }
        
        logger.info("Inference report generated")
        return report
    
    def run_inference(self, df: pd.DataFrame, target_date: str) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Run complete inference pipeline
        
        Args:
            df: Aggregated DataFrame with features
            target_date: Target date for inference
            
        Returns:
            Tuple of (predictions_df, inference_report)
        """
        logger.info(f"Running inference for {target_date}")
        
        # Prepare inference data
        df_inference = self.prepare_inference_data(df, target_date)
        
        # Make predictions
        predictions_df = self.predict_attacks(df_inference)
        
        # Assign risk tiers
        predictions_df = self.assign_risk_tiers(predictions_df)
        
        # Generate report
        inference_report = self.generate_inference_report(predictions_df)
        
        # Save results
        output_path = os.path.join(self.output_dir, 'model_predictions.csv')
        predictions_df.to_csv(output_path, index=False)
        
        report_path = os.path.join(self.output_dir, 'inference_report.yaml')
        with open(report_path, 'w') as f:
            yaml.dump(inference_report, f, default_flow_style=False)
        
        logger.info(f"Inference complete. Results saved to {output_path}")
        
        return predictions_df, inference_report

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
    df_agg, metadata = aggregator.aggregate_features_pipeline(df_clustered)
    
    # Train models
    trainer = ModelTrainer()
    results = trainer.train_all_models(df_agg)
    
    # Run inference
    inferencer = ModelInference()
    predictions_df, report = inferencer.run_inference(df_agg, '2025-01-15')
    
    print(f"Inference complete. Generated {len(predictions_df)} predictions")
    print(f"High-risk regions: {report['summary_statistics']['high_risk_count']}")
    print(f"Risk distribution: {report['risk_distribution']}")
