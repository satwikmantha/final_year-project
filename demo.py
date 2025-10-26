"""
Demo Script for Spatial-Temporal Attack Forecasting Pipeline
Demonstrates the complete pipeline with sample data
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
from infer import ModelInference
from evaluate import ModelEvaluator

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def run_demo():
    """Run the complete demo pipeline"""
    print("=" * 60)
    print("SPATIAL-TEMPORAL ATTACK FORECASTING PIPELINE DEMO")
    print("=" * 60)
    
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
    
    # Step 4: Feature aggregation
    print("\n4. Aggregating features...")
    aggregator = FeatureAggregator()
    df_agg, df_region_agg, metadata = aggregator.aggregate_features_pipeline(df_clustered)
    print(f"   Attack-type aggregated: {len(df_agg)} combinations")
    print(f"   Region aggregated: {len(df_region_agg)} combinations")
    print(f"   Features: {len(df_agg.columns)} columns")
    
    # Step 5: Model training
    print("\n5. Training models...")
    trainer = ModelTrainer()
    results = trainer.train_all_models(df_agg)
    print(f"   Best model: {results['best_model']}")
    print(f"   Best MAE: {results['best_score']:.3f}")
    
    # Step 6: Model evaluation
    print("\n6. Evaluating models...")
    evaluator = ModelEvaluator()
    evaluation_report = evaluator.generate_evaluation_report(df_agg)
    print("   Evaluation complete")
    
    # Step 7: Inference
    print("\n7. Running inference...")
    target_date = (datetime.now() + timedelta(days=7)).strftime('%Y-%m-%d')
    inferencer = ModelInference()
    predictions_df, inference_report = inferencer.run_inference(df_agg, target_date)
    
    print(f"   Generated {len(predictions_df)} predictions for {target_date}")
    print(f"   High-risk regions: {inference_report['summary_statistics']['high_risk_count']}")
    
    # Display results
    print("\n" + "=" * 60)
    print("DEMO RESULTS")
    print("=" * 60)
    
    # Risk distribution
    risk_dist = inference_report['risk_distribution']
    print(f"\nRisk Distribution:")
    for tier, count in risk_dist.items():
        print(f"  {tier}: {count} regions")
    
    # Top high-risk regions
    high_risk = inferencer.get_high_risk_regions(predictions_df, top_k=5)
    if len(high_risk) > 0:
        print(f"\nTop 5 High-Risk Regions:")
        for idx, row in high_risk.iterrows():
            print(f"  Region {row['region_id']}: {row['attack_type']} - {row['predicted_count']:.1f} attacks")
    
    # Model performance
    if 'performance_summary' in evaluation_report:
        perf = evaluation_report['performance_summary']
        print(f"\nModel Performance:")
        print(f"  Best model: {perf.get('best_model', 'N/A')}")
        print(f"  Best MAE: {perf.get('best_model_mae', 'N/A'):.3f}")
    
    # Recommendations
    if 'recommendations' in evaluation_report:
        print(f"\nRecommendations:")
        for rec in evaluation_report['recommendations']:
            print(f"  - {rec}")
    
    print(f"\nDemo completed successfully!")
    print(f"Results saved to: artifacts/")
    
    return {
        'predictions': predictions_df,
        'high_risk_regions': high_risk,
        'evaluation_report': evaluation_report
    }

def create_sample_plots():
    """Create sample visualization plots"""
    print("\n8. Creating sample plots...")
    
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
        
        # Load predictions
        predictions_path = "artifacts/model_predictions.csv"
        if os.path.exists(predictions_path):
            df_pred = pd.read_csv(predictions_path)
            
            # Set up the plotting style
            plt.style.use('default')
            sns.set_palette("husl")
            
            # Create figure with subplots
            fig, axes = plt.subplots(2, 2, figsize=(15, 12))
            fig.suptitle('Spatial-Temporal Attack Forecasting Results', fontsize=16)
            
            # 1. Risk tier distribution
            risk_counts = df_pred['risk_tier'].value_counts()
            axes[0, 0].pie(risk_counts.values, labels=risk_counts.index, autopct='%1.1f%%')
            axes[0, 0].set_title('Risk Tier Distribution')
            
            # 2. Attack type distribution
            attack_counts = df_pred['attack_type'].value_counts().head(10)
            axes[0, 1].bar(range(len(attack_counts)), attack_counts.values)
            axes[0, 1].set_xticks(range(len(attack_counts)))
            axes[0, 1].set_xticklabels(attack_counts.index, rotation=45, ha='right')
            axes[0, 1].set_title('Top 10 Attack Types')
            axes[0, 1].set_ylabel('Number of Predictions')
            
            # 3. Predicted counts distribution
            axes[1, 0].hist(df_pred['predicted_count'], bins=20, alpha=0.7, edgecolor='black')
            axes[1, 0].set_title('Distribution of Predicted Attack Counts')
            axes[1, 0].set_xlabel('Predicted Count')
            axes[1, 0].set_ylabel('Frequency')
            
            # 4. Risk tier by attack type
            risk_attack = pd.crosstab(df_pred['attack_type'], df_pred['risk_tier'])
            risk_attack.plot(kind='bar', ax=axes[1, 1], stacked=True)
            axes[1, 1].set_title('Risk Tier by Attack Type')
            axes[1, 1].set_xlabel('Attack Type')
            axes[1, 1].set_ylabel('Number of Predictions')
            axes[1, 1].tick_params(axis='x', rotation=45)
            
            plt.tight_layout()
            plt.savefig('artifacts/sample_plots.png', dpi=300, bbox_inches='tight')
            plt.close()
            
            print("   Sample plots saved to: artifacts/sample_plots.png")
            
    except ImportError:
        print("   Matplotlib/Seaborn not available, skipping plots")
    except Exception as e:
        print(f"   Error creating plots: {str(e)}")

if __name__ == "__main__":
    # Run demo
    results = run_demo()
    
    # Create sample plots
    create_sample_plots()
    
    print("\n" + "=" * 60)
    print("DEMO COMPLETED SUCCESSFULLY!")
    print("=" * 60)
    print("\nFiles generated:")
    print("  - artifacts/processed_events.parquet")
    print("  - artifacts/clustered_events.parquet")
    print("  - artifacts/aggregated_features.parquet")
    print("  - artifacts/model_predictions.csv")
    print("  - artifacts/training_results.yaml")
    print("  - artifacts/evaluation_report.yaml")
    print("  - artifacts/inference_report.yaml")
    print("  - artifacts/sample_plots.png")
    
    print("\nTo run inference for a specific date:")
    print("  python main_pipeline.py --target-date 2025-02-01")
    
    print("\nTo run with your own data:")
    print("  python main_pipeline.py --input-file your_data.csv --target-date 2025-02-01")
