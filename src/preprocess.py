"""
Data Preprocessing Module for Spatial-Temporal Attack Forecasting Pipeline
Handles data cleaning, temporal processing, and feature engineering
"""

import pandas as pd
import numpy as np
import yaml
from datetime import datetime, timezone
import logging
from typing import Dict, Any, Optional, Tuple
import os
from sklearn.preprocessing import StandardScaler
import warnings

warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DataPreprocessor:
    """Handles data preprocessing and feature engineering"""
    
    def __init__(self, config_path: str = "config/params.yaml"):
        """Initialize with configuration"""
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)
        
        self.data_config = self.config['data']
        self.features_config = self.config['features']
        self.output_dir = self.data_config['output_dir']
        os.makedirs(self.output_dir, exist_ok=True)
    
    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean and validate the raw data
        
        Args:
            df: Raw DataFrame
            
        Returns:
            Cleaned DataFrame
        """
        logger.info("Starting data cleaning process")
        original_len = len(df)
        
        # Create a copy to avoid modifying original
        df_clean = df.copy()
        
        # 1. Handle duplicates - keep latest by timestamp
        if 'ID' in df_clean.columns:
            df_clean = df_clean.drop_duplicates(subset=['ID'], keep='last')
            logger.info(f"Removed {original_len - len(df_clean)} duplicate events")
        
        # 2. Create combined timestamp
        if 'Date' in df_clean.columns and 'Time' in df_clean.columns:
            df_clean['datetime_str'] = df_clean['Date'] + ' ' + df_clean['Time']
            # Handle different datetime formats
            try:
                df_clean['ts_utc'] = pd.to_datetime(df_clean['datetime_str'], utc=True)
            except:
                # Try with mixed format parsing
                df_clean['ts_utc'] = pd.to_datetime(df_clean['datetime_str'], format='mixed', utc=True)
        else:
            logger.warning("Date/Time columns not found, using current timestamp")
            df_clean['ts_utc'] = pd.Timestamp.now(tz=timezone.utc)
        
        # 3. Remove rows with missing timestamps or coordinates
        missing_mask = (
            df_clean['ts_utc'].isna() | 
            df_clean['Latitude'].isna() | 
            df_clean['Longitude'].isna()
        )
        df_clean = df_clean[~missing_mask]
        logger.info(f"Removed {missing_mask.sum()} rows with missing critical data")
        
        # 4. Clip coordinates to valid ranges
        df_clean['Latitude'] = df_clean['Latitude'].clip(-90, 90)
        df_clean['Longitude'] = df_clean['Longitude'].clip(-180, 180)
        
        # Flag and log out-of-bounds coordinates
        invalid_lat = ((df['Latitude'] < -90) | (df['Latitude'] > 90)).sum()
        invalid_lon = ((df['Longitude'] < -180) | (df['Longitude'] > 180)).sum()
        if invalid_lat > 0 or invalid_lon > 0:
            logger.warning(f"Found {invalid_lat} invalid latitudes and {invalid_lon} invalid longitudes - clipped to valid ranges")
        
        # 5. Handle categorical data
        if 'Cyber Attack Type' in df_clean.columns:
            # Create canonical label map
            attack_types = df_clean['Cyber Attack Type'].unique()
            unknown_mask = df_clean['Cyber Attack Type'].isna()
            
            # Convert to string first to avoid categorical issues
            df_clean['Cyber Attack Type'] = df_clean['Cyber Attack Type'].astype(str)
            df_clean.loc[unknown_mask, 'Cyber Attack Type'] = 'unknown'
            df_clean['Cyber Attack Type'] = df_clean['Cyber Attack Type'].astype('category')
            logger.info(f"Found {len(attack_types)} unique attack types")
        
        # 6. Impute missing numeric values
        numeric_columns = df_clean.select_dtypes(include=[np.number]).columns
        for col in numeric_columns:
            if col not in ['Latitude', 'Longitude']:  # Don't impute coordinates
                missing_count = df_clean[col].isna().sum()
                if missing_count > 0:
                    median_val = df_clean[col].median()
                    df_clean[col].fillna(median_val, inplace=True)
                    df_clean[f'{col}_missing'] = missing_count > 0
                    logger.info(f"Imputed {missing_count} missing values in {col} with median {median_val:.2f}")
        
        logger.info(f"Data cleaning complete. {original_len} -> {len(df_clean)} records")
        return df_clean
    
    def create_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create temporal features from timestamps
        
        Args:
            df: DataFrame with ts_utc column
            
        Returns:
            DataFrame with temporal features
        """
        logger.info("Creating temporal features")
        df_temp = df.copy()
        
        # Floor timestamps to week start (Monday)
        df_temp['week_start'] = df_temp['ts_utc'].dt.to_period('W').dt.start_time
        
        # Create temporal columns
        df_temp['year'] = df_temp['ts_utc'].dt.year
        df_temp['week'] = df_temp['ts_utc'].dt.isocalendar().week
        df_temp['week_of_year'] = df_temp['ts_utc'].dt.isocalendar().week
        df_temp['day_of_week'] = df_temp['ts_utc'].dt.dayofweek
        df_temp['hour'] = df_temp['ts_utc'].dt.hour
        df_temp['is_weekend'] = df_temp['day_of_week'].isin([5, 6]).astype(int)
        
        # Create cyclical encodings
        if self.features_config.get('cyclical_encoding', True):
            # Hour cyclical encoding (24-hour period)
            df_temp['sin_hour'] = np.sin(2 * np.pi * df_temp['hour'] / 24)
            df_temp['cos_hour'] = np.cos(2 * np.pi * df_temp['hour'] / 24)
            
            # Week cyclical encoding (52-week period)
            df_temp['sin_week'] = np.sin(2 * np.pi * df_temp['week_of_year'] / 52)
            df_temp['cos_week'] = np.cos(2 * np.pi * df_temp['week_of_year'] / 52)
        
        # Create ISO week string for aggregation
        df_temp['iso_week'] = df_temp['ts_utc'].dt.strftime('%Y-W%U')
        
        logger.info("Temporal features created successfully")
        return df_temp
    
    def create_spatial_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create spatial features and convert to radians if needed
        
        Args:
            df: DataFrame with Latitude and Longitude columns
            
        Returns:
            DataFrame with spatial features
        """
        logger.info("Creating spatial features")
        df_spatial = df.copy()
        
        # Convert to radians for haversine distance calculations
        df_spatial['lat_rad'] = np.radians(df_spatial['Latitude'])
        df_spatial['lon_rad'] = np.radians(df_spatial['Longitude'])
        
        # Create spatial bins for initial grouping
        # This helps with clustering algorithms
        lat_bins = 20
        lon_bins = 20
        
        df_spatial['lat_bin'] = pd.cut(df_spatial['Latitude'], bins=lat_bins, labels=False)
        df_spatial['lon_bin'] = pd.cut(df_spatial['Longitude'], bins=lon_bins, labels=False)
        
        logger.info("Spatial features created successfully")
        return df_spatial
    
    def detect_outliers(self, df: pd.DataFrame, eps: float = 0.1) -> pd.DataFrame:
        """
        Detect and flag spatial outliers using DBSCAN
        
        Args:
            df: DataFrame with spatial coordinates
            eps: DBSCAN epsilon parameter
            
        Returns:
            DataFrame with outlier flags
        """
        logger.info("Detecting spatial outliers")
        df_outliers = df.copy()
        
        from sklearn.cluster import DBSCAN
        
        # Use a small subset for outlier detection to avoid memory issues
        sample_size = min(10000, len(df_outliers))
        sample_indices = np.random.choice(len(df_outliers), sample_size, replace=False)
        sample_coords = df_outliers.iloc[sample_indices][['lat_rad', 'lon_rad']].values
        
        # Apply DBSCAN for outlier detection
        dbscan = DBSCAN(eps=eps, min_samples=5)
        outlier_labels = dbscan.fit_predict(sample_coords)
        
        # Create outlier flag for all data
        df_outliers['is_outlier'] = False
        df_outliers.loc[sample_indices, 'is_outlier'] = outlier_labels == -1
        
        outlier_count = df_outliers['is_outlier'].sum()
        logger.info(f"Detected {outlier_count} spatial outliers ({outlier_count/len(df_outliers)*100:.2f}%)")
        
        return df_outliers
    
    def preprocess_pipeline(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Run the complete preprocessing pipeline
        
        Args:
            df: Raw DataFrame
            
        Returns:
            Preprocessed DataFrame
        """
        logger.info("Starting preprocessing pipeline")
        
        # Step 1: Clean data
        df_processed = self.clean_data(df)
        
        # Step 2: Create temporal features
        df_processed = self.create_temporal_features(df_processed)
        
        # Step 3: Create spatial features
        df_processed = self.create_spatial_features(df_processed)
        
        # Step 4: Detect outliers
        df_processed = self.detect_outliers(df_processed)
        
        # Save processed data
        output_path = os.path.join(self.output_dir, 'processed_events.parquet')
        df_processed.to_parquet(output_path, index=False)
        logger.info(f"Processed data saved to {output_path}")
        
        return df_processed

if __name__ == "__main__":
    # Example usage
    from data_ingest import DataIngestion
    
    # Load data
    ingester = DataIngestion()
    try:
        df = ingester.load_data()
    except FileNotFoundError:
        df = ingester.generate_sample_data(1000)
    
    # Preprocess data
    preprocessor = DataPreprocessor()
    df_processed = preprocessor.preprocess_pipeline(df)
    
    print(f"Preprocessing complete. Shape: {df_processed.shape}")
    print(f"Columns: {list(df_processed.columns)}")
    print(f"Temporal range: {df_processed['ts_utc'].min()} to {df_processed['ts_utc'].max()}")
