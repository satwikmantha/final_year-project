"""
Spatial Clustering Module for Spatial-Temporal Attack Forecasting Pipeline
Handles clustering coordinates into regions using various algorithms
"""

import pandas as pd
import numpy as np
import yaml
import logging
from typing import Dict, Any, Optional, Tuple, List
import os
from sklearn.cluster import DBSCAN, KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import hdbscan
import warnings

warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SpatialClusterer:
    """Handles spatial clustering of coordinates into regions"""
    
    def __init__(self, config_path: str = "config/params.yaml"):
        """Initialize with configuration"""
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)
        
        self.clustering_config = self.config['clustering']
        self.output_dir = self.config['data']['output_dir']
        os.makedirs(self.output_dir, exist_ok=True)
    
    def haversine_distance(self, lat1: float, lon1: float, lat2: float, lon2: float) -> float:
        """
        Calculate haversine distance between two points
        
        Args:
            lat1, lon1: First point coordinates
            lat2, lon2: Second point coordinates
            
        Returns:
            Distance in kilometers
        """
        R = 6371  # Earth's radius in kilometers
        
        dlat = np.radians(lat2 - lat1)
        dlon = np.radians(lon2 - lon1)
        
        a = (np.sin(dlat/2) * np.sin(dlat/2) + 
             np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * 
             np.sin(dlon/2) * np.sin(dlon/2))
        
        c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1-a))
        return R * c
    
    def cluster_with_hdbscan(self, df: pd.DataFrame) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Cluster coordinates using HDBSCAN with haversine distance
        
        Args:
            df: DataFrame with lat_rad and lon_rad columns
            
        Returns:
            Tuple of (cluster_labels, cluster_info)
        """
        logger.info("Clustering with HDBSCAN")
        
        coords = df[['lat_rad', 'lon_rad']].values
        
        # Configure HDBSCAN
        min_cluster_size = self.clustering_config.get('min_cluster_size', 20)
        min_samples = self.clustering_config.get('min_samples', 10)
        
        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=min_cluster_size,
            min_samples=min_samples,
            metric='haversine'
        )
        
        cluster_labels = clusterer.fit_predict(coords)
        
        # Calculate cluster statistics
        unique_labels = np.unique(cluster_labels)
        n_clusters = len(unique_labels) - (1 if -1 in unique_labels else 0)
        n_noise = list(cluster_labels).count(-1)
        
        cluster_info = {
            'algorithm': 'HDBSCAN',
            'n_clusters': n_clusters,
            'n_noise': n_noise,
            'noise_ratio': n_noise / len(cluster_labels),
            'min_cluster_size': min_cluster_size,
            'min_samples': min_samples
        }
        
        logger.info(f"HDBSCAN clustering complete: {n_clusters} clusters, {n_noise} noise points")
        return cluster_labels, cluster_info
    
    def cluster_with_dbscan(self, df: pd.DataFrame) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Cluster coordinates using DBSCAN
        
        Args:
            df: DataFrame with lat_rad and lon_rad columns
            
        Returns:
            Tuple of (cluster_labels, cluster_info)
        """
        logger.info("Clustering with DBSCAN")
        
        coords = df[['lat_rad', 'lon_rad']].values
        
        # Configure DBSCAN
        eps = self.clustering_config.get('eps', 0.01)
        min_samples = self.clustering_config.get('min_samples', 10)
        
        clusterer = DBSCAN(
            eps=eps,
            min_samples=min_samples,
            metric='haversine'
        )
        
        cluster_labels = clusterer.fit_predict(coords)
        
        # Calculate cluster statistics
        unique_labels = np.unique(cluster_labels)
        n_clusters = len(unique_labels) - (1 if -1 in unique_labels else 0)
        n_noise = list(cluster_labels).count(-1)
        
        cluster_info = {
            'algorithm': 'DBSCAN',
            'n_clusters': n_clusters,
            'n_noise': n_noise,
            'noise_ratio': n_noise / len(cluster_labels),
            'eps': eps,
            'min_samples': min_samples
        }
        
        logger.info(f"DBSCAN clustering complete: {n_clusters} clusters, {n_noise} noise points")
        return cluster_labels, cluster_info
    
    def cluster_with_kmeans(self, df: pd.DataFrame) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Cluster coordinates using KMeans (fallback method)
        
        Args:
            df: DataFrame with lat_rad and lon_rad columns
            
        Returns:
            Tuple of (cluster_labels, cluster_info)
        """
        logger.info("Clustering with KMeans (fallback method)")
        
        # Use projected coordinates for KMeans
        coords = df[['Latitude', 'Longitude']].values
        
        # Scale coordinates
        scaler = StandardScaler()
        coords_scaled = scaler.fit_transform(coords)
        
        # Configure KMeans
        n_clusters = self.clustering_config.get('n_clusters', 15)
        
        clusterer = KMeans(
            n_clusters=n_clusters,
            random_state=42,
            n_init=10
        )
        
        cluster_labels = clusterer.fit_predict(coords_scaled)
        
        # Calculate silhouette score
        try:
            silhouette_avg = silhouette_score(coords_scaled, cluster_labels)
        except:
            silhouette_avg = None
        
        cluster_info = {
            'algorithm': 'KMeans',
            'n_clusters': n_clusters,
            'n_noise': 0,
            'noise_ratio': 0.0,
            'silhouette_score': silhouette_avg,
            'scaler': scaler
        }
        
        logger.info(f"KMeans clustering complete: {n_clusters} clusters")
        return cluster_labels, cluster_info
    
    def calculate_cluster_centroids(self, df: pd.DataFrame, cluster_labels: np.ndarray) -> pd.DataFrame:
        """
        Calculate cluster centroids and statistics
        
        Args:
            df: DataFrame with coordinates
            cluster_labels: Cluster assignments
            
        Returns:
            DataFrame with cluster centroids and statistics
        """
        logger.info("Calculating cluster centroids")
        
        cluster_stats = []
        
        for cluster_id in np.unique(cluster_labels):
            if cluster_id == -1:  # Skip noise points
                continue
                
            cluster_mask = cluster_labels == cluster_id
            cluster_data = df[cluster_mask]
            
            # Calculate centroid
            centroid_lat = cluster_data['Latitude'].mean()
            centroid_lon = cluster_data['Longitude'].mean()
            
            # Calculate cluster statistics
            cluster_size = len(cluster_data)
            lat_std = cluster_data['Latitude'].std()
            lon_std = cluster_data['Longitude'].std()
            
            # Calculate bounding box
            lat_min, lat_max = cluster_data['Latitude'].min(), cluster_data['Latitude'].max()
            lon_min, lon_max = cluster_data['Longitude'].min(), cluster_data['Longitude'].max()
            
            cluster_stats.append({
                'region_id': cluster_id,
                'centroid_lat': centroid_lat,
                'centroid_lon': centroid_lon,
                'cluster_size': cluster_size,
                'lat_std': lat_std,
                'lon_std': lon_std,
                'lat_min': lat_min,
                'lat_max': lat_max,
                'lon_min': lon_min,
                'lon_max': lon_max
            })
        
        centroids_df = pd.DataFrame(cluster_stats)
        logger.info(f"Calculated centroids for {len(centroids_df)} clusters")
        
        return centroids_df
    
    def cluster_regions(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Main clustering pipeline
        
        Args:
            df: Preprocessed DataFrame with coordinates
            
        Returns:
            Tuple of (clustered_df, clustering_info)
        """
        logger.info("Starting spatial clustering pipeline")
        
        algorithm = self.clustering_config.get('algorithm', 'hdbscan')
        
        # Try primary clustering algorithm
        try:
            if algorithm == 'hdbscan':
                cluster_labels, cluster_info = self.cluster_with_hdbscan(df)
            elif algorithm == 'dbscan':
                cluster_labels, cluster_info = self.cluster_with_dbscan(df)
            else:
                raise ValueError(f"Unknown clustering algorithm: {algorithm}")
            
            # Check if clustering was successful
            n_clusters = cluster_info['n_clusters']
            noise_ratio = cluster_info['noise_ratio']
            
            # If too many noise points or too few clusters, fallback to KMeans
            if noise_ratio > 0.5 or n_clusters < 3:
                logger.warning(f"Primary clustering resulted in {n_clusters} clusters with {noise_ratio:.2%} noise. Falling back to KMeans.")
                cluster_labels, cluster_info = self.cluster_with_kmeans(df)
                
        except Exception as e:
            logger.warning(f"Primary clustering failed: {str(e)}. Falling back to KMeans.")
            cluster_labels, cluster_info = self.cluster_with_kmeans(df)
        
        # Add cluster labels to dataframe
        df_clustered = df.copy()
        df_clustered['region_id'] = cluster_labels
        
        # Calculate cluster centroids
        centroids_df = self.calculate_cluster_centroids(df_clustered, cluster_labels)
        
        # Save results
        clustered_path = os.path.join(self.output_dir, 'clustered_events.parquet')
        centroids_path = os.path.join(self.output_dir, 'region_centroids.parquet')
        
        df_clustered.to_parquet(clustered_path, index=False)
        centroids_df.to_parquet(centroids_path, index=False)
        
        logger.info(f"Clustering complete. Results saved to {clustered_path} and {centroids_path}")
        
        return df_clustered, cluster_info

if __name__ == "__main__":
    # Example usage
    from data_ingest import DataIngestion
    from preprocess import DataPreprocessor
    
    # Load and preprocess data
    ingester = DataIngestion()
    try:
        df = ingester.load_data()
    except FileNotFoundError:
        df = ingester.generate_sample_data(2000)
    
    preprocessor = DataPreprocessor()
    df_processed = preprocessor.preprocess_pipeline(df)
    
    # Cluster regions
    clusterer = SpatialClusterer()
    df_clustered, cluster_info = clusterer.cluster_regions(df_processed)
    
    print(f"Clustering complete. Shape: {df_clustered.shape}")
    print(f"Clustering info: {cluster_info}")
    print(f"Unique regions: {df_clustered['region_id'].nunique()}")
    print(f"Noise points: {(df_clustered['region_id'] == -1).sum()}")

