"""
Model Training Module for Spatial-Temporal Attack Forecasting Pipeline
Handles training multiple forecasting models and model selection
"""

import pandas as pd
import numpy as np
import yaml
import logging
from typing import Dict, Any, Optional, Tuple, List
import os
import joblib
from datetime import datetime
import warnings

# Model imports
from sklearn.linear_model import PoissonRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import xgboost as xgb
import lightgbm as lgb
from statsmodels.tsa.arima.model import ARIMA
import shap

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

warnings.filterwarnings('ignore')

class ModelTrainer:
    """Handles training multiple forecasting models"""
    
    def __init__(self, config_path: str = "config/params.yaml"):
        """Initialize with configuration"""
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)
        
        self.models_config = self.config['models']
        self.output_dir = self.config['data']['output_dir']
        os.makedirs(self.output_dir, exist_ok=True)
        
        # Model registry
        self.model_registry = {}
        self.training_results = {}
    
    def prepare_training_data(self, df: pd.DataFrame, split_idx: int = 0) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Prepare training and validation data for a specific split
        
        Args:
            df: Aggregated DataFrame with features
            split_idx: Split index to use
            
        Returns:
            Tuple of (X_train, X_val, y_train, y_val)
        """
        logger.info(f"Preparing training data for split {split_idx}")
        
        # Get split data
        split_col = f'split_{split_idx}'
        if split_col not in df.columns:
            raise ValueError(f"Split {split_idx} not found in data")
        
        split_data = df[df[split_col] == 1].copy()
        
        # Separate train and validation based on time
        split_metadata = self._load_split_metadata()
        val_start = pd.to_datetime(split_metadata[f'split_{split_idx}']['val_start'])
        
        train_data = split_data[split_data['week_start'] < val_start]
        val_data = split_data[split_data['week_start'] >= val_start]
        
        # Define feature columns
        feature_cols = self._get_feature_columns(df)
        
        # Prepare features and target
        X_train = train_data[feature_cols].fillna(0)
        y_train = train_data['attack_count'].values
        
        X_val = val_data[feature_cols].fillna(0)
        y_val = val_data['attack_count'].values
        
        logger.info(f"Training data: {X_train.shape}, Validation data: {X_val.shape}")
        
        return X_train, X_val, y_train, y_val
    
    def _get_feature_columns(self, df: pd.DataFrame) -> List[str]:
        """Get list of feature columns for training"""
        exclude_cols = [
            'region_id', 'iso_week', 'attack_type', 'attack_count', 'avg_lat', 'avg_lon',
            'week_start', 'time_index', 'is_test'
        ]
        
        # Add split columns
        split_cols = [col for col in df.columns if col.startswith('split_')]
        exclude_cols.extend(split_cols)
        
        feature_cols = [col for col in df.columns if col not in exclude_cols]
        return feature_cols
    
    def _load_split_metadata(self) -> Dict[str, Any]:
        """Load split metadata"""
        metadata_path = os.path.join(self.output_dir, 'feature_metadata.yaml')
        with open(metadata_path, 'r') as f:
            return yaml.safe_load(f)
    
    def train_poisson_glm(self, X_train: pd.DataFrame, y_train: np.ndarray, 
                         X_val: pd.DataFrame, y_val: np.ndarray) -> Dict[str, Any]:
        """
        Train Poisson GLM model
        
        Args:
            X_train, y_train: Training data
            X_val, y_val: Validation data
            
        Returns:
            Model results dictionary
        """
        logger.info("Training Poisson GLM model")
        
        try:
            # Train Poisson regression
            model = PoissonRegressor(
                alpha=self.config['models']['poisson_glm']['alpha'],
                max_iter=self.config['models']['poisson_glm']['max_iter']
            )
            model.fit(X_train, y_train)
            
            # Make predictions
            y_pred_train = model.predict(X_train)
            y_pred_val = model.predict(X_val)
            
            # Calculate metrics
            train_mae = mean_absolute_error(y_train, y_pred_train)
            val_mae = mean_absolute_error(y_val, y_pred_val)
            train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
            val_rmse = np.sqrt(mean_squared_error(y_val, y_pred_val))
            
            # Calculate Poisson deviance
            train_deviance = self._poisson_deviance(y_train, y_pred_train)
            val_deviance = self._poisson_deviance(y_val, y_pred_val)
            
            results = {
                'model': model,
                'model_type': 'Poisson GLM',
                'train_mae': train_mae,
                'val_mae': val_mae,
                'train_rmse': train_rmse,
                'val_rmse': val_rmse,
                'train_deviance': train_deviance,
                'val_deviance': val_deviance,
                'feature_importance': dict(zip(X_train.columns, model.coef_))
            }
            
            logger.info(f"Poisson GLM - Val MAE: {val_mae:.3f}, Val Deviance: {val_deviance:.3f}")
            return results
            
        except Exception as e:
            logger.error(f"Poisson GLM training failed: {str(e)}")
            return None
    
    def train_xgboost(self, X_train: pd.DataFrame, y_train: np.ndarray,
                     X_val: pd.DataFrame, y_val: np.ndarray) -> Dict[str, Any]:
        """
        Train XGBoost model
        
        Args:
            X_train, y_train: Training data
            X_val, y_val: Validation data
            
        Returns:
            Model results dictionary
        """
        logger.info("Training XGBoost model")
        
        try:
            # Configure XGBoost
            xgb_config = self.config['models']['xgboost']
            
            model = xgb.XGBRegressor(
                n_estimators=xgb_config['n_estimators'],
                learning_rate=xgb_config['learning_rate'],
                max_depth=xgb_config['max_depth'],
                subsample=xgb_config['subsample'],
                colsample_bytree=xgb_config['colsample_bytree'],
                objective='count:poisson',
                random_state=42,
                n_jobs=-1
            )
            
            # Train model
            model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                verbose=False
            )
            
            # Make predictions
            y_pred_train = model.predict(X_train)
            y_pred_val = model.predict(X_val)
            
            # Calculate metrics
            train_mae = mean_absolute_error(y_train, y_pred_train)
            val_mae = mean_absolute_error(y_val, y_pred_val)
            train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
            val_rmse = np.sqrt(mean_squared_error(y_val, y_pred_val))
            
            # Calculate Poisson deviance
            train_deviance = self._poisson_deviance(y_train, y_pred_train)
            val_deviance = self._poisson_deviance(y_val, y_pred_val)
            
            # Feature importance
            feature_importance = dict(zip(X_train.columns, model.feature_importances_))
            
            results = {
                'model': model,
                'model_type': 'XGBoost',
                'train_mae': train_mae,
                'val_mae': val_mae,
                'train_rmse': train_rmse,
                'val_rmse': val_rmse,
                'train_deviance': train_deviance,
                'val_deviance': val_deviance,
                'feature_importance': feature_importance,
                'best_iteration': getattr(model, 'best_iteration', None)
            }
            
            logger.info(f"XGBoost - Val MAE: {val_mae:.3f}, Val Deviance: {val_deviance:.3f}")
            return results
            
        except Exception as e:
            logger.error(f"XGBoost training failed: {str(e)}")
            return None
    
    def train_lightgbm(self, X_train: pd.DataFrame, y_train: np.ndarray,
                      X_val: pd.DataFrame, y_val: np.ndarray) -> Dict[str, Any]:
        """
        Train LightGBM model
        
        Args:
            X_train, y_train: Training data
            X_val, y_val: Validation data
            
        Returns:
            Model results dictionary
        """
        logger.info("Training LightGBM model")
        
        try:
            # Configure LightGBM
            lgb_config = self.config['models']['xgboost']  # Reuse XGBoost config
            
            train_data = lgb.Dataset(X_train, label=y_train)
            val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
            
            params = {
                'objective': 'poisson',
                'metric': 'mae',
                'boosting_type': 'gbdt',
                'num_leaves': 31,
                'learning_rate': lgb_config['learning_rate'],
                'feature_fraction': lgb_config['colsample_bytree'],
                'bagging_fraction': lgb_config['subsample'],
                'bagging_freq': 5,
                'verbose': -1,
                'random_state': 42
            }
            
            # Train model
            model = lgb.train(
                params,
                train_data,
                valid_sets=[val_data],
                num_boost_round=lgb_config['n_estimators'],
                callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)]
            )
            
            # Make predictions
            y_pred_train = model.predict(X_train)
            y_pred_val = model.predict(X_val)
            
            # Calculate metrics
            train_mae = mean_absolute_error(y_train, y_pred_train)
            val_mae = mean_absolute_error(y_val, y_pred_val)
            train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
            val_rmse = np.sqrt(mean_squared_error(y_val, y_pred_val))
            
            # Calculate Poisson deviance
            train_deviance = self._poisson_deviance(y_train, y_pred_train)
            val_deviance = self._poisson_deviance(y_val, y_pred_val)
            
            # Feature importance
            feature_importance = dict(zip(X_train.columns, model.feature_importance()))
            
            results = {
                'model': model,
                'model_type': 'LightGBM',
                'train_mae': train_mae,
                'val_mae': val_mae,
                'train_rmse': train_rmse,
                'val_rmse': val_rmse,
                'train_deviance': train_deviance,
                'val_deviance': val_deviance,
                'feature_importance': feature_importance,
                'best_iteration': model.best_iteration
            }
            
            logger.info(f"LightGBM - Val MAE: {val_mae:.3f}, Val Deviance: {val_deviance:.3f}")
            return results
            
        except Exception as e:
            logger.error(f"LightGBM training failed: {str(e)}")
            return None
    
    def train_arima(self, df: pd.DataFrame, region_id: int, attack_type: str) -> Dict[str, Any]:
        """
        Train ARIMA model for specific region-attack combination
        
        Args:
            df: Aggregated DataFrame
            region_id: Region ID
            attack_type: Attack type
            
        Returns:
            Model results dictionary
        """
        logger.info(f"Training ARIMA for region {region_id}, attack {attack_type}")
        
        try:
            # Filter data for specific region-attack combination
            ts_data = df[
                (df['region_id'] == region_id) & 
                (df['attack_type'] == attack_type)
            ].sort_values('week_start')
            
            if len(ts_data) < 10:  # Need minimum data points
                return None
            
            # Fit ARIMA model
            model = ARIMA(ts_data['attack_count'], order=(1, 1, 1))
            model_fit = model.fit()
            
            # Make predictions
            y_pred = model_fit.fittedvalues
            y_actual = ts_data['attack_count'].values
            
            # Calculate metrics
            mae = mean_absolute_error(y_actual, y_pred)
            rmse = np.sqrt(mean_squared_error(y_actual, y_pred))
            deviance = self._poisson_deviance(y_actual, y_pred)
            
            results = {
                'model': model_fit,
                'model_type': 'ARIMA',
                'region_id': region_id,
                'attack_type': attack_type,
                'mae': mae,
                'rmse': rmse,
                'deviance': deviance,
                'aic': model_fit.aic,
                'bic': model_fit.bic
            }
            
            logger.info(f"ARIMA - MAE: {mae:.3f}, Deviance: {deviance:.3f}")
            return results
            
        except Exception as e:
            logger.error(f"ARIMA training failed: {str(e)}")
            return None
    
    def _poisson_deviance(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calculate Poisson deviance"""
        y_pred = np.maximum(y_pred, 1e-10)  # Avoid log(0)
        return 2 * np.sum(y_true * np.log(y_true / y_pred) - (y_true - y_pred))
    
    def train_all_models(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Train all models and select the best one
        
        Args:
            df: Aggregated DataFrame with features
            
        Returns:
            Training results dictionary
        """
        logger.info("Training all models")
        
        # Prepare training data for first split
        X_train, X_val, y_train, y_val = self.prepare_training_data(df, split_idx=0)
        
        # Train models
        models = {}
        
        # Poisson GLM
        poisson_results = self.train_poisson_glm(X_train, y_train, X_val, y_val)
        if poisson_results:
            models['poisson_glm'] = poisson_results
        
        # XGBoost
        xgb_results = self.train_xgboost(X_train, y_train, X_val, y_val)
        if xgb_results:
            models['xgboost'] = xgb_results
        
        # LightGBM
        lgb_results = self.train_lightgbm(X_train, y_train, X_val, y_val)
        if lgb_results:
            models['lightgbm'] = lgb_results
        
        # Select best model based on validation MAE
        best_model = None
        best_score = float('inf')
        
        for model_name, results in models.items():
            if results['val_mae'] < best_score:
                best_score = results['val_mae']
                best_model = model_name
        
        # Save models
        model_dir = os.path.join(self.output_dir, 'models')
        os.makedirs(model_dir, exist_ok=True)
        
        for model_name, results in models.items():
            model_path = os.path.join(model_dir, f'{model_name}.joblib')
            joblib.dump(results['model'], model_path)
            results['model_path'] = model_path
        
        # Save training results (without model objects)
        training_results = {
            'best_model': best_model,
            'best_score': float(best_score),
            'training_date': datetime.now().isoformat(),
            'feature_columns': self._get_feature_columns(df)
        }
        
        # Add model metrics without the actual model objects
        model_metrics = {}
        for model_name, results in models.items():
            model_metrics[model_name] = {
                'model_type': results['model_type'],
                'train_mae': float(results['train_mae']),
                'val_mae': float(results['val_mae']),
                'train_rmse': float(results['train_rmse']),
                'val_rmse': float(results['val_rmse']),
                'train_deviance': float(results['train_deviance']),
                'val_deviance': float(results['val_deviance']),
                'model_path': results['model_path']
            }
        
        training_results['model_metrics'] = model_metrics
        
        results_path = os.path.join(self.output_dir, 'training_results.yaml')
        with open(results_path, 'w') as f:
            yaml.dump(training_results, f, default_flow_style=False)
        
        logger.info(f"Training complete. Best model: {best_model} (MAE: {best_score:.3f})")
        
        return training_results

if __name__ == "__main__":
    # Example usage
    from data_ingest import DataIngestion
    from preprocess import DataPreprocessor
    from cluster_regions import SpatialClusterer
    from aggregate_features import FeatureAggregator
    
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
    
    print(f"Training complete. Best model: {results['best_model']}")
    print(f"Best score: {results['best_score']:.3f}")
