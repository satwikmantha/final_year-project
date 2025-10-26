"""
Region-Focused Demo Script for Spatial-Temporal Attack Forecasting Pipeline
Demonstrates region-specific predictions for particular regions per week/month
"""

import os
import sys
import logging
from datetime import datetime, timedelta
import pandas as pd

# Add src to path
sys.path.append('src')

from data_ingest import DataIngestion
from preprocess import DataPreprocessor
from cluster_regions import SpatialClusterer
from aggregate_features import FeatureAggregator
from train_models import ModelTrainer
from region_infer import RegionInference

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def run_region_demo():
    """Run the region-focused demo pipeline"""
    print("=" * 70)
    print("REGION-SPECIFIC ATTACK FORECASTING PIPELINE DEMO")
    print("=" * 70)
    
    # Step 1: Generate sample data
    print("\n1. Generating sample data...")
    ingester = DataIngestion()
    df = ingester.generate_sample_data(5000)
    print(f"   Generated {len(df)} sample records")
    
    # Step 2: Data preprocessing
    print("\n2. Preprocessing data...")
    preprocessor = DataPreprocessor()
    df_processed = preprocessor.preprocess_pipeline(df)
    print(f"   Processed {len(df_processed)} records")
    
    # Step 3: Spatial clustering
    print("\n3. Clustering regions...")
    clusterer = SpatialClusterer()
    df_clustered, cluster_info = clusterer.cluster_regions(df_processed)
    print(f"   Identified {cluster_info['n_clusters']} regions")
    print(f"   Noise points: {cluster_info['n_noise']} ({cluster_info['noise_ratio']:.1%})")
    
    # Step 4: Feature aggregation (both attack-type and region-level)
    print("\n4. Aggregating features...")
    aggregator = FeatureAggregator()
    df_agg, df_region_agg, metadata = aggregator.aggregate_features_pipeline(df_clustered)
    print(f"   Attack-type aggregated: {len(df_agg)} combinations")
    print(f"   Region aggregated: {len(df_region_agg)} combinations")
    print(f"   Features: {len(df_region_agg.columns)} columns")
    
    # Step 5: Model training (using attack-type data)
    print("\n5. Training models...")
    trainer = ModelTrainer()
    results = trainer.train_all_models(df_agg)
    print(f"   Best model: {results['best_model']}")
    print(f"   Best MAE: {results['best_score']:.3f}")
    
    # Step 6: Region inference
    print("\n6. Running region-specific inference...")
    region_inferencer = RegionInference()
    
    # Get available regions
    regions = region_inferencer.get_available_regions(df_region_agg)
    print(f"   Available regions: {len(regions)}")
    
    # Display region information
    print(f"\n   Region Information:")
    for i, region in enumerate(regions[:5]):  # Show first 5 regions
        print(f"     Region {region['region_id']}: "
              f"Lat({region['latitude']:.2f}), Lon({region['longitude']:.2f}), "
              f"Total Attacks: {region['total_attacks']}, "
              f"Avg/Week: {region['avg_attacks_per_week']:.1f}")
    
    # Predict for specific regions
    target_date = (datetime.now() + timedelta(days=7)).strftime('%Y-%m-%d')
    region_ids = [r['region_id'] for r in regions[:10]]  # Predict for first 10 regions
    
    print(f"\n   Predicting for {len(region_ids)} regions for {target_date}...")
    
    # Weekly predictions
    weekly_predictions = region_inferencer.predict_multiple_regions(
        df_region_agg, region_ids, target_date, 'week'
    )
    
    # Monthly predictions
    monthly_predictions = region_inferencer.predict_multiple_regions(
        df_region_agg, region_ids, target_date, 'month'
    )
    
    print(f"   Generated {len(weekly_predictions)} weekly predictions")
    print(f"   Generated {len(monthly_predictions)} monthly predictions")
    
    # Generate reports
    weekly_report = region_inferencer.generate_region_report(weekly_predictions)
    monthly_report = region_inferencer.generate_region_report(monthly_predictions)
    
    # Save results
    weekly_df = pd.DataFrame(weekly_predictions)
    monthly_df = pd.DataFrame(monthly_predictions)
    
    weekly_output_path = os.path.join('artifacts', 'region_weekly_predictions.csv')
    monthly_output_path = os.path.join('artifacts', 'region_monthly_predictions.csv')
    
    weekly_df.to_csv(weekly_output_path, index=False)
    monthly_df.to_csv(monthly_output_path, index=False)
    
    # Display results
    print("\n" + "=" * 70)
    print("REGION PREDICTION RESULTS")
    print("=" * 70)
    
    # Weekly predictions summary
    print(f"\n📅 WEEKLY PREDICTIONS ({target_date}):")
    print(f"   Total regions predicted: {len(weekly_predictions)}")
    print(f"   Risk distribution: {weekly_report['risk_distribution']}")
    print(f"   Average predicted attacks: {weekly_report['summary_statistics']['avg_predicted_count']:.1f}")
    print(f"   Total predicted attacks: {weekly_report['summary_statistics']['total_predicted_attacks']:.1f}")
    
    # Top risky regions (weekly)
    print(f"\n   🔴 Top 5 Risky Regions (Weekly):")
    for i, region in enumerate(weekly_report['top_risky_regions'][:5], 1):
        print(f"     {i}. Region {region['region_id']}: {region['predicted_attack_count']:.1f} attacks "
              f"({region['risk_tier']} risk)")
    
    # Monthly predictions summary
    print(f"\n📅 MONTHLY PREDICTIONS ({target_date}):")
    print(f"   Total regions predicted: {len(monthly_predictions)}")
    print(f"   Risk distribution: {monthly_report['risk_distribution']}")
    print(f"   Average predicted attacks: {monthly_report['summary_statistics']['avg_predicted_count']:.1f}")
    print(f"   Total predicted attacks: {monthly_report['summary_statistics']['total_predicted_attacks']:.1f}")
    
    # Top risky regions (monthly)
    print(f"\n   🔴 Top 5 Risky Regions (Monthly):")
    for i, region in enumerate(monthly_report['top_risky_regions'][:5], 1):
        print(f"     {i}. Region {region['region_id']}: {region['predicted_attack_count']:.1f} attacks "
              f"({region['risk_tier']} risk)")
    
    # Detailed region analysis
    print(f"\n📊 DETAILED REGION ANALYSIS:")
    print(f"   Region ID | Lat/Lon | Weekly | Monthly | Risk Tier | Diversity")
    print(f"   " + "-" * 60)
    
    for i, (weekly, monthly) in enumerate(zip(weekly_predictions[:10], monthly_predictions[:10])):
        print(f"   {weekly['region_id']:8d} | "
              f"{weekly['region_latitude']:6.2f},{weekly['region_longitude']:6.2f} | "
              f"{weekly['predicted_attack_count']:6.1f} | "
              f"{monthly['predicted_attack_count']:7.1f} | "
              f"{weekly['risk_tier']:9s} | "
              f"{weekly['attack_type_diversity']:8.1f}")
    
    print(f"\nDemo completed successfully!")
    print(f"Results saved to: artifacts/region_weekly_predictions.csv")
    print(f"Results saved to: artifacts/region_monthly_predictions.csv")
    
    return {
        'weekly_predictions': weekly_predictions,
        'monthly_predictions': monthly_predictions,
        'weekly_report': weekly_report,
        'monthly_report': monthly_report,
        'regions': regions
    }

def create_region_plots():
    """Create region-focused visualization plots"""
    print("\n7. Creating region-focused plots...")
    
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
        
        # Load predictions
        weekly_path = "artifacts/region_weekly_predictions.csv"
        monthly_path = "artifacts/region_monthly_predictions.csv"
        
        if os.path.exists(weekly_path) and os.path.exists(monthly_path):
            weekly_df = pd.read_csv(weekly_path)
            monthly_df = pd.read_csv(monthly_path)
            
            # Set up the plotting style
            plt.style.use('default')
            sns.set_palette("husl")
            
            # Create figure with subplots
            fig, axes = plt.subplots(2, 3, figsize=(18, 12))
            fig.suptitle('Region-Specific Attack Forecasting Results', fontsize=16)
            
            # 1. Weekly vs Monthly predictions scatter
            axes[0, 0].scatter(weekly_df['predicted_attack_count'], 
                             monthly_df['predicted_attack_count'], 
                             alpha=0.7, s=60)
            axes[0, 0].plot([0, weekly_df['predicted_attack_count'].max()], 
                          [0, weekly_df['predicted_attack_count'].max() * 4], 
                          'r--', alpha=0.5, label='4x weekly')
            axes[0, 0].set_xlabel('Weekly Predictions')
            axes[0, 0].set_ylabel('Monthly Predictions')
            axes[0, 0].set_title('Weekly vs Monthly Predictions')
            axes[0, 0].legend()
            
            # 2. Risk tier distribution (weekly)
            risk_counts = weekly_df['risk_tier'].value_counts()
            axes[0, 1].pie(risk_counts.values, labels=risk_counts.index, autopct='%1.1f%%')
            axes[0, 1].set_title('Weekly Risk Distribution')
            
            # 3. Risk tier distribution (monthly)
            risk_counts_monthly = monthly_df['risk_tier'].value_counts()
            axes[0, 2].pie(risk_counts_monthly.values, labels=risk_counts_monthly.index, autopct='%1.1f%%')
            axes[0, 2].set_title('Monthly Risk Distribution')
            
            # 4. Attack count distribution (weekly)
            axes[1, 0].hist(weekly_df['predicted_attack_count'], bins=15, alpha=0.7, edgecolor='black')
            axes[1, 0].set_title('Weekly Attack Count Distribution')
            axes[1, 0].set_xlabel('Predicted Attack Count')
            axes[1, 0].set_ylabel('Number of Regions')
            
            # 5. Attack count distribution (monthly)
            axes[1, 1].hist(monthly_df['predicted_attack_count'], bins=15, alpha=0.7, edgecolor='black')
            axes[1, 1].set_title('Monthly Attack Count Distribution')
            axes[1, 1].set_xlabel('Predicted Attack Count')
            axes[1, 1].set_ylabel('Number of Regions')
            
            # 6. Attack type diversity vs predicted count
            axes[1, 2].scatter(weekly_df['attack_type_diversity'], 
                             weekly_df['predicted_attack_count'], 
                             alpha=0.7, s=60)
            axes[1, 2].set_xlabel('Attack Type Diversity')
            axes[1, 2].set_ylabel('Predicted Attack Count')
            axes[1, 2].set_title('Diversity vs Attack Count')
            
            plt.tight_layout()
            plt.savefig('artifacts/region_plots.png', dpi=300, bbox_inches='tight')
            plt.close()
            
            print("   Region plots saved to: artifacts/region_plots.png")
            
    except ImportError:
        print("   Matplotlib/Seaborn not available, skipping plots")
    except Exception as e:
        print(f"   Error creating plots: {str(e)}")

if __name__ == "__main__":
    # Run region demo
    results = run_region_demo()
    
    # Create region plots
    create_region_plots()
    
    print("\n" + "=" * 70)
    print("REGION DEMO COMPLETED SUCCESSFULLY!")
    print("=" * 70)
    print("\nFiles generated:")
    print("  - artifacts/region_weekly_predictions.csv")
    print("  - artifacts/region_monthly_predictions.csv")
    print("  - artifacts/region_plots.png")
    print("  - artifacts/region_aggregated_features.parquet")
    print("  - artifacts/region_feature_metadata.yaml")
    
    print("\nTo predict for a specific region:")
    print("  python -c \"from src.region_infer import RegionInference; import pandas as pd;")
    print("  df = pd.read_parquet('artifacts/region_aggregated_features.parquet');")
    print("  inferencer = RegionInference();")
    print("  result = inferencer.predict_region_attacks(inferencer.prepare_region_inference_data(df, 0, '2025-02-01'));")
    print("  print(result)\"")

