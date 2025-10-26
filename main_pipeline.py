"""
Main Pipeline Script for Spatial-Temporal Attack Forecasting
Runs the complete end-to-end pipeline
"""

import os
import sys
import logging
import argparse
from datetime import datetime
import yaml
import pandas as pd

# Add src to path
sys.path.append('src')

from data_ingest import DataIngestion
from preprocess import DataPreprocessor
from cluster_regions import SpatialClusterer
from aggregate_features import FeatureAggregator
from train_models import ModelTrainer
from infer import ModelInference
from region_infer import RegionInference
from evaluate import ModelEvaluator

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class AttackForecastingPipeline:
    """Main pipeline class for spatial-temporal attack forecasting"""
    
    def __init__(self, config_path: str = "config/params.yaml"):
        """Initialize pipeline with configuration"""
        self.config_path = config_path
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)
        
        self.output_dir = self.config['data']['output_dir']
        os.makedirs(self.output_dir, exist_ok=True)
        
        # Initialize components
        self.ingester = DataIngestion(config_path)
        self.preprocessor = DataPreprocessor(config_path)
        self.clusterer = SpatialClusterer(config_path)
        self.aggregator = FeatureAggregator(config_path)
        self.trainer = ModelTrainer(config_path)
        self.inferencer = ModelInference(config_path)
        self.region_inferencer = RegionInference(config_path)
        self.evaluator = ModelEvaluator(config_path)
    
    def run_full_pipeline(self, input_file: str = None, target_date: str = None):
        """
        Run the complete pipeline
        
        Args:
            input_file: Path to input CSV file
            target_date: Target date for inference
        """
        logger.info("Starting full pipeline execution")
        start_time = datetime.now()
        
        try:
            # Step 1: Data Ingestion
            logger.info("Step 1: Data Ingestion")
            if input_file:
                df = self.ingester.load_data(input_file)
            else:
                df = self.ingester.load_data()
            
            # Validate data
            validation_report = self.ingester.validate_data_structure(df)
            logger.info(f"Data validation: {validation_report['total_records']} records loaded")
            
            # Step 2: Data Preprocessing
            logger.info("Step 2: Data Preprocessing")
            df_processed = self.preprocessor.preprocess_pipeline(df)
            logger.info(f"Preprocessing complete: {df_processed.shape[0]} records processed")
            
            # Step 3: Spatial Clustering
            logger.info("Step 3: Spatial Clustering")
            df_clustered, cluster_info = self.clusterer.cluster_regions(df_processed)
            logger.info(f"Clustering complete: {cluster_info['n_clusters']} regions identified")
            
            # Step 4: Feature Aggregation
            logger.info("Step 4: Feature Aggregation")
            df_agg, df_region_agg, metadata = self.aggregator.aggregate_features_pipeline(df_clustered)
            logger.info(f"Feature aggregation complete: {df_agg.shape[0]} attack-type records, {df_region_agg.shape[0]} region records")
            
            # Step 5: Model Training
            logger.info("Step 5: Model Training")
            training_results = self.trainer.train_all_models(df_agg)
            logger.info(f"Training complete: Best model is {training_results['best_model']}")
            
            # Step 6: Model Evaluation
            logger.info("Step 6: Model Evaluation")
            evaluation_report = self.evaluator.generate_evaluation_report(df_agg)
            logger.info("Evaluation complete")
            
            # Step 7: Inference (if target date provided)
            if target_date:
                logger.info(f"Step 7: Inference for {target_date}")
                predictions_df, inference_report = self.inferencer.run_inference(df_agg, target_date)
                logger.info(f"Inference complete: {len(predictions_df)} predictions generated")
                
                # Get high-risk regions
                high_risk = self.inferencer.get_high_risk_regions(predictions_df, top_k=10)
                logger.info(f"High-risk regions identified: {len(high_risk)}")
                
                return {
                    'status': 'success',
                    'predictions': predictions_df,
                    'high_risk_regions': high_risk,
                    'inference_report': inference_report,
                    'evaluation_report': evaluation_report
                }
            else:
                return {
                    'status': 'success',
                    'evaluation_report': evaluation_report
                }
                
        except Exception as e:
            logger.error(f"Pipeline failed: {str(e)}")
            return {
                'status': 'error',
                'error': str(e)
            }
        finally:
            end_time = datetime.now()
            duration = (end_time - start_time).total_seconds()
            logger.info(f"Pipeline execution completed in {duration:.2f} seconds")
    
    def run_inference_only(self, target_date: str):
        """
        Run inference only (assumes models are already trained)
        
        Args:
            target_date: Target date for inference
        """
        logger.info(f"Running inference only for {target_date}")
        
        try:
            # Load aggregated data
            df_agg_path = os.path.join(self.output_dir, 'aggregated_features.parquet')
            if not os.path.exists(df_agg_path):
                raise FileNotFoundError("Aggregated features not found. Please run full pipeline first.")
            
            import pandas as pd
            df_agg = pd.read_parquet(df_agg_path)
            
            # Run inference
            predictions_df, inference_report = self.inferencer.run_inference(df_agg, target_date)
            
            # Get high-risk regions
            high_risk = self.inferencer.get_high_risk_regions(predictions_df, top_k=10)
            
            logger.info(f"Inference complete: {len(predictions_df)} predictions generated")
            
            return {
                'status': 'success',
                'predictions': predictions_df,
                'high_risk_regions': high_risk,
                'inference_report': inference_report
            }
            
        except Exception as e:
            logger.error(f"Inference failed: {str(e)}")
            return {
                'status': 'error',
                'error': str(e)
            }
    
    def run_region_predictions(self, input_file: str = None, target_date: str = None, 
                             region_ids: list = None, prediction_period: str = 'week'):
        """
        Run region-specific predictions
        
        Args:
            input_file: Path to input CSV file
            target_date: Target date for inference
            region_ids: List of region IDs to predict (if None, predicts for all)
            prediction_period: 'week' or 'month'
        """
        logger.info("Starting region-specific prediction pipeline")
        start_time = datetime.now()
        
        try:
            # Step 1: Data Ingestion
            logger.info("Step 1: Data Ingestion")
            if input_file:
                df = self.ingester.load_data(input_file)
            else:
                df = self.ingester.load_data()
            
            # Step 2: Data Preprocessing
            logger.info("Step 2: Data Preprocessing")
            df_processed = self.preprocessor.preprocess_pipeline(df)
            
            # Step 3: Spatial Clustering
            logger.info("Step 3: Spatial Clustering")
            df_clustered, cluster_info = self.clusterer.cluster_regions(df_processed)
            
            # Step 4: Feature Aggregation
            logger.info("Step 4: Feature Aggregation")
            df_agg, df_region_agg, metadata = self.aggregator.aggregate_features_pipeline(df_clustered)
            
            # Step 5: Model Training (if not already done)
            logger.info("Step 5: Model Training")
            training_results = self.trainer.train_all_models(df_agg)
            
            # Step 6: Region Predictions
            logger.info("Step 6: Region Predictions")
            
            # Get available regions
            regions = self.region_inferencer.get_available_regions(df_region_agg)
            
            if region_ids is None:
                region_ids = [r['region_id'] for r in regions]
            
            # Filter to available regions only
            available_region_ids = [r['region_id'] for r in regions]
            region_ids = [rid for rid in region_ids if rid in available_region_ids]
            
            if not region_ids:
                raise ValueError("No valid region IDs provided")
            
            # Make predictions
            predictions = self.region_inferencer.predict_multiple_regions(
                df_region_agg, region_ids, target_date, prediction_period
            )
            
            # Generate report
            report = self.region_inferencer.generate_region_report(predictions)
            
            # Save results
            predictions_df = pd.DataFrame(predictions)
            output_path = os.path.join(self.output_dir, f'region_{prediction_period}_predictions.csv')
            predictions_df.to_csv(output_path, index=False)
            
            logger.info(f"Region predictions complete. Results saved to {output_path}")
            
            return {
                'status': 'success',
                'predictions': predictions,
                'report': report,
                'regions': regions,
                'prediction_period': prediction_period
            }
                
        except Exception as e:
            logger.error(f"Region prediction pipeline failed: {str(e)}")
            return {
                'status': 'error',
                'error': str(e)
            }
        finally:
            end_time = datetime.now()
            duration = (end_time - start_time).total_seconds()
            logger.info(f"Region prediction pipeline execution completed in {duration:.2f} seconds")

def main():
    """Main function for command-line interface"""
    parser = argparse.ArgumentParser(description='Spatial-Temporal Attack Forecasting Pipeline')
    parser.add_argument('--input-file', type=str, help='Path to input CSV file')
    parser.add_argument('--target-date', type=str, help='Target date for inference (YYYY-MM-DD)')
    parser.add_argument('--inference-only', action='store_true', help='Run inference only')
    parser.add_argument('--region-predictions', action='store_true', help='Run region-specific predictions')
    parser.add_argument('--region-ids', type=str, help='Comma-separated list of region IDs to predict')
    parser.add_argument('--prediction-period', type=str, choices=['week', 'month'], default='week', help='Prediction period (week or month)')
    parser.add_argument('--config', type=str, default='config/params.yaml', help='Path to config file')
    
    args = parser.parse_args()
    
    # Initialize pipeline
    pipeline = AttackForecastingPipeline(args.config)
    
    if args.region_predictions:
        if not args.target_date:
            logger.error("Target date is required for region predictions")
            sys.exit(1)
        
        region_ids = None
        if args.region_ids:
            region_ids = [int(x.strip()) for x in args.region_ids.split(',')]
        
        result = pipeline.run_region_predictions(
            args.input_file, 
            args.target_date, 
            region_ids, 
            args.prediction_period
        )
    elif args.inference_only:
        if not args.target_date:
            logger.error("Target date is required for inference-only mode")
            sys.exit(1)
        
        result = pipeline.run_inference_only(args.target_date)
    else:
        result = pipeline.run_full_pipeline(args.input_file, args.target_date)
    
    if result['status'] == 'success':
        logger.info("Pipeline completed successfully")
        
        if 'predictions' in result:
            print(f"\n=== INFERENCE RESULTS ===")
            print(f"Total predictions: {len(result['predictions'])}")
            
            if 'high_risk_regions' in result:
                print(f"High-risk regions: {len(result['high_risk_regions'])}")
                
                if len(result['high_risk_regions']) > 0:
                    print(f"\nTop 5 High-Risk Regions:")
                    for idx, row in result['high_risk_regions'].head(5).iterrows():
                        print(f"  Region {row['region_id']}: {row['attack_type']} - {row['predicted_count']:.1f} attacks")
            
            if 'report' in result:
                report = result['report']
                print(f"Risk distribution: {report['risk_distribution']}")
                print(f"Average predicted count: {report['summary_statistics']['avg_predicted_count']:.1f}")
                print(f"Total predicted attacks: {report['summary_statistics']['total_predicted_attacks']:.1f}")
        
        if 'evaluation_report' in result:
            eval_report = result['evaluation_report']
            if 'performance_summary' in eval_report:
                perf = eval_report['performance_summary']
                print(f"\n=== MODEL PERFORMANCE ===")
                print(f"Best model: {perf.get('best_model', 'N/A')}")
                print(f"Best MAE: {perf.get('best_model_mae', 'N/A'):.3f}")
                
                if 'recommendations' in eval_report:
                    print(f"\n=== RECOMMENDATIONS ===")
                    for rec in eval_report['recommendations']:
                        print(f"  - {rec}")
    else:
        logger.error(f"Pipeline failed: {result['error']}")
        sys.exit(1)

if __name__ == "__main__":
    main()
