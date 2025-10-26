"""
Data Ingestion Module for Spatial-Temporal Attack Forecasting Pipeline
Handles reading raw event logs and initial data validation
"""

import pandas as pd
import numpy as np
import yaml
from datetime import datetime, timezone
import logging
from typing import Dict, Any, Optional, Tuple
import os

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DataIngestion:
    """Handles data ingestion and initial validation"""
    
    def __init__(self, config_path: str = "config/params.yaml"):
        """Initialize with configuration"""
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)
        
        self.data_config = self.config['data']
        self.output_dir = self.data_config['output_dir']
        os.makedirs(self.output_dir, exist_ok=True)
    
    def load_data(self, file_path: Optional[str] = None) -> pd.DataFrame:
        """
        Load raw event data from CSV file
        
        Args:
            file_path: Path to CSV file, defaults to config
            
        Returns:
            Raw DataFrame with event data
        """
        if file_path is None:
            file_path = self.data_config['input_file']
        
        logger.info(f"Loading data from {file_path}")
        
        try:
            # Read with dtype hints for better performance
            dtype_hints = {
                'ID': 'string',
                'Latitude': 'float64',
                'Longitude': 'float64',
                'Cyber Attack Type': 'category',
                'IoT Device Type': 'string',
                'Date': 'string',
                'Time': 'string'
            }
            
            df = pd.read_csv(file_path, dtype=dtype_hints)
            logger.info(f"Successfully loaded {len(df)} records")
            
            return df
            
        except FileNotFoundError:
            logger.error(f"File not found: {file_path}")
            raise
        except Exception as e:
            logger.error(f"Error loading data: {str(e)}")
            raise
    
    def validate_data_structure(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Validate data structure and quality
        
        Args:
            df: Raw DataFrame
            
        Returns:
            Validation report dictionary
        """
        report = {
            'total_records': len(df),
            'missing_timestamp': 0,
            'missing_coordinates': 0,
            'invalid_latitude': 0,
            'invalid_longitude': 0,
            'duplicate_events': 0,
            'unique_attack_types': 0,
            'date_range': None,
            'coordinate_bounds': None
        }
        
        # Check for missing timestamps
        if 'Date' in df.columns and 'Time' in df.columns:
            df['datetime_str'] = df['Date'] + ' ' + df['Time']
            missing_timestamp = df['datetime_str'].isna().sum()
            report['missing_timestamp'] = missing_timestamp
        
        # Check for missing coordinates
        missing_coords = (df['Latitude'].isna() | df['Longitude'].isna()).sum()
        report['missing_coordinates'] = missing_coords
        
        # Check coordinate validity
        invalid_lat = ((df['Latitude'] < -90) | (df['Latitude'] > 90)).sum()
        invalid_lon = ((df['Longitude'] < -180) | (df['Longitude'] > 180)).sum()
        report['invalid_latitude'] = invalid_lat
        report['invalid_longitude'] = invalid_lon
        
        # Check for duplicates
        if 'ID' in df.columns:
            duplicates = df['ID'].duplicated().sum()
            report['duplicate_events'] = duplicates
        
        # Count unique attack types
        if 'Cyber Attack Type' in df.columns:
            report['unique_attack_types'] = df['Cyber Attack Type'].nunique()
        
        # Date range
        try:
            if 'Date' in df.columns:
                dates = pd.to_datetime(df['Date'])
                report['date_range'] = {
                    'start': dates.min().isoformat(),
                    'end': dates.max().isoformat()
                }
        except:
            report['date_range'] = "Unable to parse dates"
        
        # Coordinate bounds
        valid_coords = df.dropna(subset=['Latitude', 'Longitude'])
        if len(valid_coords) > 0:
            report['coordinate_bounds'] = {
                'lat_min': valid_coords['Latitude'].min(),
                'lat_max': valid_coords['Latitude'].max(),
                'lon_min': valid_coords['Longitude'].min(),
                'lon_max': valid_coords['Longitude'].max()
            }
        
        logger.info(f"Data validation complete: {report}")
        return report
    
    def generate_sample_data(self, n_samples: int = 10000) -> pd.DataFrame:
        """
        Generate synthetic sample data for testing
        
        Args:
            n_samples: Number of samples to generate
            
        Returns:
            Synthetic DataFrame
        """
        logger.info(f"Generating {n_samples} synthetic samples")
        
        np.random.seed(42)
        
        # Generate random coordinates (global distribution)
        latitudes = np.random.uniform(-90, 90, n_samples)
        longitudes = np.random.uniform(-180, 180, n_samples)
        
        # Generate timestamps (last 2 years)
        start_date = datetime(2023, 1, 1)
        end_date = datetime(2025, 1, 1)
        date_range = pd.date_range(start_date, end_date, freq='H')
        timestamps = pd.Series(np.random.choice(date_range, n_samples))
        
        # Attack types
        attack_types = [
            'Ransomware', 'Phishing', 'Malware', 'DDoS', 'SQL Injection',
            'Cross-Site Scripting (XSS)', 'Session Hijacking', 'Trojan Horse',
            'Social Engineering', 'Man-in-the-Middle'
        ]
        
        # IoT Device types
        device_types = [
            'Security Camera', 'Smart Door Lock', 'Voice Assistant', 'Traffic Sensor',
            'Smart Meter', 'Industrial Sensor', 'Medical Device', 'Smart Thermostat'
        ]
        
        # Location types
        location_types = [
            'Residential', 'Commercial', 'Industrial', 'Government', 'Healthcare',
            'Education', 'Transportation', 'Critical Infrastructure'
        ]
        
        data = {
            'ID': [f"EVENT_{i:06d}" for i in range(n_samples)],
            'Latitude': latitudes,
            'Longitude': longitudes,
            'Location Type': np.random.choice(location_types, n_samples),
            'Elevation (m)': np.random.uniform(0, 5000, n_samples),
            'Population Density (people/km²)': np.random.uniform(100, 10000, n_samples),
            'Temperature (°C)': np.random.uniform(-30, 50, n_samples),
            'Humidity (%)': np.random.uniform(20, 100, n_samples),
            'Rainfall (mm)': np.random.exponential(5, n_samples),
            'Infrastructure Type': np.random.choice(['Power Grid', 'Water System', 'Transportation', 'Communication'], n_samples),
            'Air Quality Index (AQI)': np.random.uniform(0, 500, n_samples),
            'Traffic Flow (vehicles/hour)': np.random.uniform(0, 10000, n_samples),
            'Public Transport Station': np.random.choice(['Metro Station', 'Bus Stop', 'Train Station', 'None'], n_samples),
            'Cyber Attack Type': np.random.choice(attack_types, n_samples),
            'IoT Device Category': np.random.choice(['Smart Home', 'Industrial IoT', 'Smart City', 'Healthcare IoT'], n_samples),
            'IoT Device Type': np.random.choice(device_types, n_samples),
        'Date': timestamps.dt.strftime('%Y-%m-%d'),
        'Time': timestamps.dt.strftime('%H:%M:%S')
        }
        
        df = pd.DataFrame(data)
        logger.info(f"Generated synthetic data with {len(df)} records")
        return df

if __name__ == "__main__":
    # Example usage
    ingester = DataIngestion()
    
    # Load real data
    try:
        df = ingester.load_data()
        validation_report = ingester.validate_data_structure(df)
        print("Validation Report:")
        for key, value in validation_report.items():
            print(f"  {key}: {value}")
    except FileNotFoundError:
        print("Real data not found, generating synthetic data...")
        df = ingester.generate_sample_data(5000)
        validation_report = ingester.validate_data_structure(df)
        print("Synthetic Data Validation Report:")
        for key, value in validation_report.items():
            print(f"  {key}: {value}")
