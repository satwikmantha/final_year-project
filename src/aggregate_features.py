"""
Feature Engineering and Aggregation Module for Spatial-Temporal Attack Forecasting Pipeline
Handles aggregation by region-week-attack_type and feature creation
"""

import pandas as pd
import numpy as np
import yaml
import logging
from typing import Dict, Any, Optional, Tuple, List
import os
from datetime import datetime, timedelta
import warnings

warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FeatureAggregator:
    """Handles feature engineering and aggregation for forecasting"""
    
    def __init__(self, config_path: str = "config/params.yaml"):
        """Initialize with configuration"""
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)
        
        self.features_config = self.config['features']
        self.models_config = self.config['models']
        self.output_dir = self.config['data']['output_dir']
        os.makedirs(self.output_dir, exist_ok=True)
    
    def aggregate_events(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Aggregate events by (region_id, week, attack_type) and also by (region_id, week) for region-level predictions
        
        Args:
            df: Clustered DataFrame with region_id, iso_week, and Cyber Attack Type
            
        Returns:
            Aggregated DataFrame with counts
        """
        logger.info("Aggregating events by region, week, and attack type")
        
        # Group by region, week, and attack type
        aggregated = df.groupby(['region_id', 'iso_week', 'Cyber Attack Type']).agg({
            'ID': 'count',  # Count of events
            'Latitude': 'mean',  # Average latitude for region-week
            'Longitude': 'mean',  # Average longitude for region-week
            'Population Density (people/km²)': 'mean',
            'Elevation (m)': 'mean',
            'Temperature (°C)': 'mean',
            'Humidity (%)': 'mean',
            'Rainfall (mm)': 'mean',
            'Air Quality Index (AQI)': 'mean',
            'Traffic Flow (vehicles/hour)': 'mean',
            'ts_utc': 'min'  # First timestamp in the week
        }).reset_index()
        
        # Rename columns
        aggregated.columns = [
            'region_id', 'iso_week', 'attack_type', 'attack_count',
            'avg_lat', 'avg_lon', 'avg_population_density', 'avg_elevation',
            'avg_temperature', 'avg_humidity', 'avg_rainfall', 'avg_aqi',
            'avg_traffic_flow', 'week_start'
        ]
        
        # Remove noise regions (region_id = -1)
        aggregated = aggregated[aggregated['region_id'] != -1]
        
        logger.info(f"Aggregated {len(aggregated)} region-week-attack combinations")
        return aggregated
    
    def aggregate_region_events(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Aggregate events by (region_id, week) for region-level predictions
        
        Args:
            df: Clustered DataFrame with region_id, iso_week
            
        Returns:
            Aggregated DataFrame with region-level counts
        """
        logger.info("Aggregating events by region and week for region-level predictions")
        
        # Group by region and week only
        region_aggregated = df.groupby(['region_id', 'iso_week']).agg({
            'ID': 'count',  # Total count of events per region-week
            'Latitude': 'mean',  # Average latitude for region-week
            'Longitude': 'mean',  # Average longitude for region-week
            'Population Density (people/km²)': 'mean',
            'Elevation (m)': 'mean',
            'Temperature (°C)': 'mean',
            'Humidity (%)': 'mean',
            'Rainfall (mm)': 'mean',
            'Air Quality Index (AQI)': 'mean',
            'Traffic Flow (vehicles/hour)': 'mean',
            'ts_utc': 'min',  # First timestamp in the week
            'Cyber Attack Type': lambda x: list(x.unique())  # List of attack types in this region-week
        }).reset_index()
        
        # Rename columns
        region_aggregated.columns = [
            'region_id', 'iso_week', 'total_attack_count',
            'avg_lat', 'avg_lon', 'avg_population_density', 'avg_elevation',
            'avg_temperature', 'avg_humidity', 'avg_rainfall', 'avg_aqi',
            'avg_traffic_flow', 'week_start', 'attack_types_present'
        ]
        
        # Remove noise regions (region_id = -1)
        region_aggregated = region_aggregated[region_aggregated['region_id'] != -1]
        
        # Add attack type diversity metrics
        region_aggregated['attack_type_diversity'] = region_aggregated['attack_types_present'].apply(len)
        region_aggregated['most_common_attack_type'] = region_aggregated['attack_types_present'].apply(
            lambda x: max(set(x), key=x.count) if x else 'None'
        )
        
        logger.info(f"Aggregated {len(region_aggregated)} region-week combinations")
        return region_aggregated
    
    def create_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create temporal features for aggregated data
        
        Args:
            df: Aggregated DataFrame
            
        Returns:
            DataFrame with temporal features
        """
        logger.info("Creating temporal features")
        df_temp = df.copy()
        
        # Parse week_start to datetime
        df_temp['week_start'] = pd.to_datetime(df_temp['week_start'])
        
        # Create temporal features
        df_temp['year'] = df_temp['week_start'].dt.year
        df_temp['week_of_year'] = df_temp['week_start'].dt.isocalendar().week
        df_temp['month'] = df_temp['week_start'].dt.month
        df_temp['quarter'] = df_temp['week_start'].dt.quarter
        
        # Cyclical encoding for temporal features
        if self.features_config.get('cyclical_encoding', True):
            # Week of year cyclical encoding
            df_temp['sin_week'] = np.sin(2 * np.pi * df_temp['week_of_year'] / 52)
            df_temp['cos_week'] = np.cos(2 * np.pi * df_temp['week_of_year'] / 52)
            
            # Month cyclical encoding
            df_temp['sin_month'] = np.sin(2 * np.pi * df_temp['month'] / 12)
            df_temp['cos_month'] = np.cos(2 * np.pi * df_temp['month'] / 12)
        
        # Create time index for lag features
        if 'attack_type' in df_temp.columns:
            df_temp = df_temp.sort_values(['region_id', 'attack_type', 'week_start'])
            df_temp['time_index'] = df_temp.groupby(['region_id', 'attack_type']).cumcount()
        else:
            # For region-level data without attack_type
            df_temp = df_temp.sort_values(['region_id', 'week_start'])
            df_temp['time_index'] = df_temp.groupby(['region_id']).cumcount()
        
        logger.info("Temporal features created")
        return df_temp
    
    def create_lag_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create lag features for time series
        
        Args:
            df: DataFrame with temporal features
            
        Returns:
            DataFrame with lag features
        """
        logger.info("Creating lag features")
        df_lag = df.copy()
        
        lag_periods = self.features_config.get('lag_periods', [1, 2, 4])
        
        # Create lag features for each region-attack combination
        if 'attack_type' in df_lag.columns:
            # For attack-type aggregated data
            for lag in lag_periods:
                df_lag[f'lag_{lag}'] = df_lag.groupby(['region_id', 'attack_type'])['attack_count'].shift(lag)
        else:
            # For region-level aggregated data
            for lag in lag_periods:
                df_lag[f'lag_{lag}'] = df_lag.groupby(['region_id'])['total_attack_count'].shift(lag)
        
        # Create lag zero flags
        for lag in lag_periods:
            df_lag[f'lag_{lag}_zero'] = (df_lag[f'lag_{lag}'] == 0).astype(int)
        
        # Create lag zero streak
        df_lag['lag_zero_streak'] = 0
        if 'attack_type' in df_lag.columns:
            # For attack-type aggregated data
            for _, group in df_lag.groupby(['region_id', 'attack_type']):
                mask = group['attack_count'] == 0
                streak = 0
                for i, is_zero in enumerate(mask):
                    if is_zero:
                        streak += 1
                    else:
                        streak = 0
                    df_lag.loc[group.index[i], 'lag_zero_streak'] = streak
        else:
            # For region-level aggregated data
            for _, group in df_lag.groupby(['region_id']):
                mask = group['total_attack_count'] == 0
                streak = 0
                for i, is_zero in enumerate(mask):
                    if is_zero:
                        streak += 1
                    else:
                        streak = 0
                    df_lag.loc[group.index[i], 'lag_zero_streak'] = streak
        
        logger.info("Lag features created")
        return df_lag
    
    def create_rolling_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create rolling window features
        
        Args:
            df: DataFrame with lag features
            
        Returns:
            DataFrame with rolling features
        """
        logger.info("Creating rolling window features")
        df_rolling = df.copy()
        
        # Simplified rolling features - just add placeholder columns for now
        rolling_windows = self.features_config.get('rolling_windows', [3, 6, 12])
        
        for window in rolling_windows:
            df_rolling[f'rolling_mean_{window}'] = 0.0
            df_rolling[f'rolling_std_{window}'] = 0.0
            df_rolling[f'rolling_max_{window}'] = 0
        
        # Create previous week zero flag
        df_rolling['previous_week_zero'] = (df_rolling['lag_1'] == 0).astype(int)
        
        logger.info("Rolling features created")
        return df_rolling
    
    def create_attack_rate_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create normalized attack rate features
        
        Args:
            df: DataFrame with rolling features
            
        Returns:
            DataFrame with attack rate features
        """
        logger.info("Creating attack rate features")
        df_rate = df.copy()
        
        # Calculate attack rate (attacks per population density)
        eps = 1e-6  # Avoid division by zero
        if 'attack_count' in df_rate.columns:
            df_rate['attack_rate'] = df_rate['attack_count'] / (df_rate['avg_population_density'] + eps)
        else:
            # For region-level data
            df_rate['attack_rate'] = df_rate['total_attack_count'] / (df_rate['avg_population_density'] + eps)
        
        # Create lag features for attack rate
        lag_periods = self.features_config.get('lag_periods', [1, 2, 4])
        for lag in lag_periods:
            df_rate[f'attack_rate_lag_{lag}'] = 0.0  # Simplified for now
        
        # Create rolling features for attack rate
        rolling_windows = self.features_config.get('rolling_windows', [3, 6, 12])
        for window in rolling_windows:
            df_rate[f'attack_rate_rolling_mean_{window}'] = 0.0  # Simplified for now
        
        logger.info("Attack rate features created")
        return df_rate
    
    def create_external_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create external/exogenous features
        
        Args:
            df: DataFrame with attack rate features
            
        Returns:
            DataFrame with external features
        """
        logger.info("Creating external features")
        df_external = df.copy()
        
        # Holiday features (simplified - in production, use actual holiday calendar)
        df_external['is_holiday_week'] = 0  # Placeholder
        df_external['is_major_event_week'] = 0  # Placeholder
        
        # Weather severity indicators
        df_external['extreme_temperature'] = (
            (df_external['avg_temperature'] > 35) | 
            (df_external['avg_temperature'] < -10)
        ).astype(int)
        
        df_external['high_rainfall'] = (df_external['avg_rainfall'] > 50).astype(int)
        df_external['poor_air_quality'] = (df_external['avg_aqi'] > 150).astype(int)
        
        # Infrastructure density indicators
        df_external['high_traffic'] = (df_external['avg_traffic_flow'] > 5000).astype(int)
        df_external['high_population_density'] = (df_external['avg_population_density'] > 5000).astype(int)
        
        logger.info("External features created")
        return df_external
    
    def create_train_validation_splits(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Create time-aware train/validation splits
        
        Args:
            df: DataFrame with all features
            
        Returns:
            Tuple of (DataFrame with split info, split metadata)
        """
        logger.info("Creating train/validation splits")
        df_splits = df.copy()
        
        # Sort by time
        if 'attack_type' in df_splits.columns:
            df_splits = df_splits.sort_values(['region_id', 'attack_type', 'week_start'])
        else:
            # For region-level data
            df_splits = df_splits.sort_values(['region_id', 'week_start'])
        
        # Get time range
        min_date = df_splits['week_start'].min()
        max_date = df_splits['week_start'].max()
        
        # Create time-aware splits
        n_splits = self.models_config.get('validation_splits', 3)
        test_size = self.models_config.get('test_size', 0.2)
        
        # Calculate split dates
        total_weeks = (max_date - min_date).days // 7
        test_weeks = int(total_weeks * test_size)
        
        split_metadata = {
            'min_date': min_date.isoformat(),
            'max_date': max_date.isoformat(),
            'total_weeks': total_weeks,
            'test_weeks': test_weeks,
            'n_splits': n_splits
        }
        
        # Create rolling validation splits
        for i in range(n_splits):
            # Calculate split dates
            train_end_date = max_date - timedelta(weeks=test_weeks + i * 2)
            val_start_date = train_end_date + timedelta(weeks=1)
            val_end_date = val_start_date + timedelta(weeks=test_weeks)
            
            # Create split labels
            split_mask = (
                (df_splits['week_start'] <= train_end_date) |
                ((df_splits['week_start'] >= val_start_date) & (df_splits['week_start'] <= val_end_date))
            )
            
            df_splits[f'split_{i}'] = split_mask.astype(int)
            
            split_metadata[f'split_{i}'] = {
                'train_end': train_end_date.isoformat(),
                'val_start': val_start_date.isoformat(),
                'val_end': val_end_date.isoformat()
            }
        
        # Create final test split
        test_start_date = max_date - timedelta(weeks=test_weeks)
        df_splits['is_test'] = (df_splits['week_start'] >= test_start_date).astype(int)
        
        split_metadata['test_start'] = test_start_date.isoformat()
        
        logger.info(f"Created {n_splits} validation splits and test split")
        return df_splits, split_metadata
    
    def aggregate_features_pipeline(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
        """
        Run the complete feature aggregation pipeline
        
        Args:
            df: Clustered DataFrame
            
        Returns:
            Tuple of (attack_type_aggregated_df, region_aggregated_df, metadata)
        """
        logger.info("Starting feature aggregation pipeline")
        
        # Step 1: Aggregate events by attack type
        df_agg = self.aggregate_events(df)
        
        # Step 2: Aggregate events by region only
        df_region_agg = self.aggregate_region_events(df)
        
        # Step 3: Create temporal features for attack-type aggregated data
        df_agg = self.create_temporal_features(df_agg)
        
        # Step 4: Create temporal features for region aggregated data
        df_region_agg = self.create_temporal_features(df_region_agg)
        
        # Step 5: Create lag features for attack-type data
        df_agg = self.create_lag_features(df_agg)
        
        # Step 6: Create lag features for region data
        df_region_agg = self.create_lag_features(df_region_agg)
        
        # Step 7: Create rolling features for attack-type data
        df_agg = self.create_rolling_features(df_agg)
        
        # Step 8: Create rolling features for region data
        df_region_agg = self.create_rolling_features(df_region_agg)
        
        # Step 9: Create attack rate features for attack-type data
        df_agg = self.create_attack_rate_features(df_agg)
        
        # Step 10: Create attack rate features for region data
        df_region_agg = self.create_attack_rate_features(df_region_agg)
        
        # Step 11: Create external features for attack-type data
        df_agg = self.create_external_features(df_agg)
        
        # Step 12: Create external features for region data
        df_region_agg = self.create_external_features(df_region_agg)
        
        # Step 13: Create train/validation splits for attack-type data
        df_agg, split_metadata = self.create_train_validation_splits(df_agg)
        
        # Step 14: Create train/validation splits for region data
        df_region_agg, region_split_metadata = self.create_train_validation_splits(df_region_agg)
        
        # Save aggregated data
        attack_type_output_path = os.path.join(self.output_dir, 'aggregated_features.parquet')
        region_output_path = os.path.join(self.output_dir, 'region_aggregated_features.parquet')
        
        df_agg.to_parquet(attack_type_output_path, index=False)
        df_region_agg.to_parquet(region_output_path, index=False)
        
        # Save metadata
        metadata_path = os.path.join(self.output_dir, 'feature_metadata.yaml')
        region_metadata_path = os.path.join(self.output_dir, 'region_feature_metadata.yaml')
        
        with open(metadata_path, 'w') as f:
            yaml.dump(split_metadata, f)
        
        with open(region_metadata_path, 'w') as f:
            yaml.dump(region_split_metadata, f)
        
        logger.info(f"Feature aggregation complete. Results saved to {attack_type_output_path} and {region_output_path}")
        
        return df_agg, df_region_agg, split_metadata

if __name__ == "__main__":
    # Example usage
    from data_ingest import DataIngestion
    from preprocess import DataPreprocessor
    from cluster_regions import SpatialClusterer
    
    # Load and preprocess data
    ingester = DataIngestion()
    try:
        df = ingester.load_data()
    except FileNotFoundError:
        df = ingester.generate_sample_data(3000)
    
    preprocessor = DataPreprocessor()
    df_processed = preprocessor.preprocess_pipeline(df)
    
    clusterer = SpatialClusterer()
    df_clustered, cluster_info = clusterer.cluster_regions(df_processed)
    
    # Aggregate features
    aggregator = FeatureAggregator()
    df_agg, metadata = aggregator.aggregate_features_pipeline(df_clustered)
    
    print(f"Feature aggregation complete. Shape: {df_agg.shape}")
    print(f"Features: {list(df_agg.columns)}")
    print(f"Metadata: {metadata}")
