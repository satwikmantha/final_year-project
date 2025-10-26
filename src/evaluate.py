"""
Evaluation Module for Spatial-Temporal Attack Forecasting Pipeline
Handles model evaluation, monitoring, and performance tracking
"""

import pandas as pd
import numpy as np
import yaml
import logging
from typing import Dict, Any, Optional, Tuple, List
import os
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings

warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ModelEvaluator:
    """Handles model evaluation and monitoring"""
    
    def __init__(self, config_path: str = "config/params.yaml"):
        """Initialize with configuration"""
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)
        
        self.monitoring_config = self.config['monitoring']
        self.output_dir = self.config['data']['output_dir']
        os.makedirs(self.output_dir, exist_ok=True)
    
    def calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """
        Calculate evaluation metrics
        
        Args:
            y_true: True values
            y_pred: Predicted values
            
        Returns:
            Dictionary of metrics
        """
        # Basic metrics
        mae = np.mean(np.abs(y_true - y_pred))
        rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
        mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100
        
        # Poisson deviance
        y_pred_safe = np.maximum(y_pred, 1e-10)
        poisson_deviance = 2 * np.sum(y_true * np.log(y_true / y_pred_safe) - (y_true - y_pred_safe))
        
        # MASE (Mean Absolute Scaled Error) - using naive forecast as baseline
        naive_forecast = np.roll(y_true, 1)
        naive_forecast[0] = y_true[0]
        mase = mae / np.mean(np.abs(y_true - naive_forecast))
        
        # R-squared
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        r_squared = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
        
        return {
            'mae': mae,
            'rmse': rmse,
            'mape': mape,
            'poisson_deviance': poisson_deviance,
            'mase': mase,
            'r_squared': r_squared
        }
    
    def evaluate_model_performance(self, df: pd.DataFrame, model_name: str) -> Dict[str, Any]:
        """
        Evaluate model performance on test data
        
        Args:
            df: Aggregated DataFrame with features
            model_name: Name of the model to evaluate
            
        Returns:
            Evaluation results dictionary
        """
        logger.info(f"Evaluating {model_name} model performance")
        
        # Get test data
        test_data = df[df['is_test'] == 1].copy()
        
        if len(test_data) == 0:
            logger.warning("No test data available for evaluation")
            return None
        
        # Load model
        model_path = os.path.join(self.output_dir, 'models', f'{model_name}.joblib')
        if not os.path.exists(model_path):
            logger.error(f"Model {model_name} not found at {model_path}")
            return None
        
        import joblib
        model = joblib.load(model_path)
        
        # Prepare features
        feature_columns = self._get_feature_columns(df)
        X_test = test_data[feature_columns].fillna(0)
        y_test = test_data['attack_count'].values
        
        # Make predictions
        if hasattr(model, 'predict'):
            y_pred = model.predict(X_test)
        else:
            y_pred = model.predict(X_test)
        
        # Ensure non-negative predictions
        y_pred = np.maximum(y_pred, 0)
        
        # Calculate metrics
        metrics = self.calculate_metrics(y_test, y_pred)
        
        # Calculate per-region metrics
        region_metrics = self._calculate_region_metrics(test_data, y_pred)
        
        # Calculate per-attack-type metrics
        attack_metrics = self._calculate_attack_metrics(test_data, y_pred)
        
        # Calculate risk tier accuracy
        risk_accuracy = self._calculate_risk_accuracy(test_data, y_pred)
        
        evaluation_results = {
            'model_name': model_name,
            'evaluation_date': datetime.now().isoformat(),
            'test_samples': len(test_data),
            'overall_metrics': metrics,
            'region_metrics': region_metrics,
            'attack_metrics': attack_metrics,
            'risk_accuracy': risk_accuracy
        }
        
        logger.info(f"Evaluation complete for {model_name}")
        return evaluation_results
    
    def _get_feature_columns(self, df: pd.DataFrame) -> List[str]:
        """Get list of feature columns"""
        exclude_cols = [
            'region_id', 'iso_week', 'attack_type', 'attack_count', 'avg_lat', 'avg_lon',
            'week_start', 'time_index', 'is_test'
        ]
        
        split_cols = [col for col in df.columns if col.startswith('split_')]
        exclude_cols.extend(split_cols)
        
        return [col for col in df.columns if col not in exclude_cols]
    
    def _calculate_region_metrics(self, test_data: pd.DataFrame, y_pred: np.ndarray) -> Dict[str, Any]:
        """Calculate metrics per region"""
        region_metrics = {}
        
        for region_id in test_data['region_id'].unique():
            region_mask = test_data['region_id'] == region_id
            region_y_true = test_data[region_mask]['attack_count'].values
            region_y_pred = y_pred[region_mask]
            
            if len(region_y_true) > 0:
                metrics = self.calculate_metrics(region_y_true, region_y_pred)
                region_metrics[f'region_{region_id}'] = metrics
        
        return region_metrics
    
    def _calculate_attack_metrics(self, test_data: pd.DataFrame, y_pred: np.ndarray) -> Dict[str, Any]:
        """Calculate metrics per attack type"""
        attack_metrics = {}
        
        for attack_type in test_data['attack_type'].unique():
            attack_mask = test_data['attack_type'] == attack_type
            attack_y_true = test_data[attack_mask]['attack_count'].values
            attack_y_pred = y_pred[attack_mask]
            
            if len(attack_y_true) > 0:
                metrics = self.calculate_metrics(attack_y_true, attack_y_pred)
                attack_metrics[attack_type] = metrics
        
        return attack_metrics
    
    def _calculate_risk_accuracy(self, test_data: pd.DataFrame, y_pred: np.ndarray) -> Dict[str, float]:
        """Calculate risk tier accuracy"""
        # Define risk tiers
        low_threshold = self.config['risk_tiers']['low_threshold']
        medium_threshold = self.config['risk_tiers']['medium_threshold']
        
        def assign_tier(count):
            if count < low_threshold:
                return 'Low'
            elif count < medium_threshold:
                return 'Medium'
            else:
                return 'High'
        
        # Assign tiers to true and predicted values
        true_tiers = test_data['attack_count'].apply(assign_tier)
        pred_tiers = pd.Series(y_pred, index=test_data.index).apply(assign_tier)
        
        # Calculate accuracy
        accuracy = (true_tiers == pred_tiers).mean()
        
        # Calculate per-tier accuracy
        tier_accuracies = {}
        for tier in ['Low', 'Medium', 'High']:
            tier_mask = true_tiers == tier
            if tier_mask.sum() > 0:
                tier_accuracy = (pred_tiers[tier_mask] == tier).mean()
                tier_accuracies[tier] = tier_accuracy
        
        return {
            'overall_accuracy': accuracy,
            'tier_accuracies': tier_accuracies
        }
    
    def detect_drift(self, df: pd.DataFrame, window_size: int = 4) -> Dict[str, Any]:
        """
        Detect feature drift in recent data
        
        Args:
            df: Aggregated DataFrame
            window_size: Number of weeks to consider for drift detection
            
        Returns:
            Drift detection results
        """
        logger.info("Detecting feature drift")
        
        # Get recent data
        recent_data = df.tail(window_size * 10)  # Approximate number of records per week
        
        # Get historical data
        historical_data = df.head(-window_size * 10)
        
        if len(historical_data) == 0 or len(recent_data) == 0:
            logger.warning("Insufficient data for drift detection")
            return None
        
        # Select numeric features for drift detection
        numeric_features = df.select_dtypes(include=[np.number]).columns
        drift_results = {}
        
        for feature in numeric_features:
            if feature in ['region_id', 'attack_count', 'time_index']:
                continue
            
            hist_values = historical_data[feature].dropna()
            recent_values = recent_data[feature].dropna()
            
            if len(hist_values) == 0 or len(recent_values) == 0:
                continue
            
            # Calculate drift using Kolmogorov-Smirnov test
            from scipy.stats import ks_2samp
            try:
                statistic, p_value = ks_2samp(hist_values, recent_values)
                drift_results[feature] = {
                    'ks_statistic': statistic,
                    'p_value': p_value,
                    'drift_detected': p_value < 0.05,
                    'hist_mean': hist_values.mean(),
                    'recent_mean': recent_values.mean(),
                    'hist_std': hist_values.std(),
                    'recent_std': recent_values.std()
                }
            except:
                drift_results[feature] = {
                    'ks_statistic': None,
                    'p_value': None,
                    'drift_detected': False,
                    'hist_mean': hist_values.mean(),
                    'recent_mean': recent_values.mean(),
                    'hist_std': hist_values.std(),
                    'recent_std': recent_values.std()
                }
        
        # Count features with drift
        drift_count = sum(1 for result in drift_results.values() if result['drift_detected'])
        drift_percentage = (drift_count / len(drift_results)) * 100 if drift_results else 0
        
        drift_summary = {
            'drift_detection_date': datetime.now().isoformat(),
            'window_size_weeks': window_size,
            'total_features_checked': len(drift_results),
            'features_with_drift': drift_count,
            'drift_percentage': drift_percentage,
            'drift_threshold': self.monitoring_config['drift_threshold'],
            'drift_alert': drift_percentage > self.monitoring_config['drift_threshold'] * 100,
            'feature_drift_details': drift_results
        }
        
        logger.info(f"Drift detection complete. {drift_count} features show drift ({drift_percentage:.1f}%)")
        return drift_summary
    
    def generate_evaluation_report(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Generate comprehensive evaluation report
        
        Args:
            df: Aggregated DataFrame with features
            
        Returns:
            Evaluation report dictionary
        """
        logger.info("Generating evaluation report")
        
        # Load training results to get model names
        results_path = os.path.join(self.output_dir, 'training_results.yaml')
        if not os.path.exists(results_path):
            logger.error("No training results found")
            return None
        
        with open(results_path, 'r') as f:
            training_results = yaml.safe_load(f)
        
        # Evaluate each model
        model_evaluations = {}
        for model_name in training_results['model_metrics'].keys():
            evaluation = self.evaluate_model_performance(df, model_name)
            if evaluation:
                model_evaluations[model_name] = evaluation
        
        # Detect drift
        drift_results = self.detect_drift(df)
        
        # Generate performance summary
        performance_summary = self._generate_performance_summary(model_evaluations)
        
        # Create evaluation report
        evaluation_report = {
            'evaluation_date': datetime.now().isoformat(),
            'model_evaluations': model_evaluations,
            'performance_summary': performance_summary,
            'drift_detection': drift_results,
            'recommendations': self._generate_recommendations(model_evaluations, drift_results)
        }
        
        # Save report
        report_path = os.path.join(self.output_dir, 'evaluation_report.yaml')
        with open(report_path, 'w') as f:
            yaml.dump(evaluation_report, f, default_flow_style=False)
        
        logger.info("Evaluation report generated")
        return evaluation_report
    
    def _generate_performance_summary(self, model_evaluations: Dict[str, Any]) -> Dict[str, Any]:
        """Generate performance summary across models"""
        if not model_evaluations:
            return {}
        
        # Find best model by MAE
        best_model = min(model_evaluations.keys(), 
                        key=lambda x: model_evaluations[x]['overall_metrics']['mae'])
        
        # Calculate average metrics
        avg_metrics = {}
        for metric in ['mae', 'rmse', 'mape', 'poisson_deviance', 'mase', 'r_squared']:
            values = [model_evaluations[model]['overall_metrics'][metric] 
                     for model in model_evaluations.keys()]
            avg_metrics[metric] = np.mean(values)
        
        return {
            'best_model': best_model,
            'best_model_mae': model_evaluations[best_model]['overall_metrics']['mae'],
            'average_metrics': avg_metrics,
            'total_models_evaluated': len(model_evaluations)
        }
    
    def _generate_recommendations(self, model_evaluations: Dict[str, Any], 
                                drift_results: Dict[str, Any]) -> List[str]:
        """Generate recommendations based on evaluation results"""
        recommendations = []
        
        if not model_evaluations:
            recommendations.append("No models available for evaluation")
            return recommendations
        
        # Performance recommendations
        best_model = min(model_evaluations.keys(), 
                        key=lambda x: model_evaluations[x]['overall_metrics']['mae'])
        best_mae = model_evaluations[best_model]['overall_metrics']['mae']
        
        if best_mae > 5:
            recommendations.append("Model performance is poor (MAE > 5). Consider retraining with more data or different features.")
        elif best_mae > 2:
            recommendations.append("Model performance is moderate (MAE > 2). Consider feature engineering or hyperparameter tuning.")
        else:
            recommendations.append("Model performance is good (MAE <= 2). Continue monitoring for drift.")
        
        # Drift recommendations
        if drift_results and drift_results.get('drift_alert', False):
            recommendations.append("Feature drift detected. Consider retraining the model with recent data.")
        
        # Risk tier accuracy recommendations
        for model_name, evaluation in model_evaluations.items():
            risk_accuracy = evaluation.get('risk_accuracy', {})
            overall_accuracy = risk_accuracy.get('overall_accuracy', 0)
            
            if overall_accuracy < 0.7:
                recommendations.append(f"Risk tier accuracy is low for {model_name} ({overall_accuracy:.2f}). Consider adjusting risk thresholds.")
        
        return recommendations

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
    
    # Evaluate models
    evaluator = ModelEvaluator()
    evaluation_report = evaluator.generate_evaluation_report(df_agg)
    
    print("Evaluation complete")
    print(f"Best model: {evaluation_report['performance_summary']['best_model']}")
    print(f"Best MAE: {evaluation_report['performance_summary']['best_model_mae']:.3f}")
    print(f"Recommendations: {evaluation_report['recommendations']}")
