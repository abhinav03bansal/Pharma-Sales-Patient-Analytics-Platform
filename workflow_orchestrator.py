"""
Workflow Orchestrator
Master controller for end-to-end pharma analytics pipeline
KNIME/Dataiku-style workflow automation
"""

import sys
import time
from pathlib import Path
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Import all modules
try:
    from data_ingestion import PharmaDataGenerator, DataValidator
    from cleaning import DataCleaner
    from transformations import KPIEngine, FeatureEngineer
    from sales_analysis import SalesAnalyzer
    from patient_analytics import PatientAnalyzer
    from forecasting import ForecastingEngine
    from ml_discontinuation_model import DiscontinuationPredictor
    from heor_simulation import HEORSimulator
except ImportError as e:
    print(f"Import error: {e}")
    print("Make sure all modules are in the same directory or in PYTHONPATH")
    sys.exit(1)


class WorkflowOrchestrator:
    """
    Master workflow orchestrator
    
    Pipeline Flow:
    1. Data Ingestion → 2. Cleaning → 3. Transformation → 4. Analytics
       ↓                  ↓             ↓                  ↓
    5. Forecasting    → 6. ML Models → 7. HEOR Simulation → 8. Reporting
    """
    
    def __init__(self, config=None):
        self.config = config or self.get_default_config()
        self.start_time = None
        self.execution_log = []
        self.results = {}
    
    def get_default_config(self):
        """Default pipeline configuration"""
        return {
            'data': {
                'n_patients': 10000,
                'sales_months': 36,
                'seed': 42
            },
            'forecasting': {
                'brands': ['BrandX', 'BrandY'],
                'regions': ['Northeast', 'Southeast'],
                'forecast_periods': 12
            },
            'ml': {
                'test_size': 0.2,
                'cv_folds': 5
            },
            'heor': {
                'adherence_improvements': [10, 15, 20],
                'discontinuation_reductions': [15, 20, 25]
            },
            'output_dir': 'dashboards'
        }
    
    def log(self, stage, message, status='INFO'):
        """Log execution messages"""
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        log_entry = {
            'timestamp': timestamp,
            'stage': stage,
            'message': message,
            'status': status
        }
        self.execution_log.append(log_entry)
        
        # Print with color
        colors = {
            'INFO': '\033[94m',  # Blue
            'SUCCESS': '\033[92m',  # Green
            'WARNING': '\033[93m',  # Yellow
            'ERROR': '\033[91m',  # Red
            'ENDC': '\033[0m'
        }
        
        color = colors.get(status, colors['INFO'])
        print(f"{color}[{timestamp}] {stage}: {message}{colors['ENDC']}")
    
    def node_1_data_ingestion(self):
        """Node 1: Generate and validate raw data"""
        self.log('NODE-1', 'Starting Data Ingestion', 'INFO')
        
        try:
            # Generate data
            generator = PharmaDataGenerator(seed=self.config['data']['seed'])
            
            sales_df = generator.generate_commercial_sales(
                months=self.config['data']['sales_months']
            )
            patient_df = generator.generate_patient_journey(
                n_patients=self.config['data']['n_patients']
            )
            promo_df = generator.generate_promotional_spend(
                months=self.config['data']['sales_months']
            )
            
            # Validate
            validator = DataValidator()
            validator.validate_sales_data(sales_df)
            validator.validate_patient_data(patient_df)
            validator.validate_promo_data(promo_df)
            
            # Save
            data_dir = Path('data/raw')
            data_dir.mkdir(parents=True, exist_ok=True)
            
            sales_df.to_csv(data_dir / 'commercial_sales.csv', index=False)
            patient_df.to_csv(data_dir / 'patient_journey.csv', index=False)
            promo_df.to_csv(data_dir / 'promotional_spend.csv', index=False)
            
            self.results['raw_data'] = {
                'sales': sales_df,
                'patient': patient_df,
                'promo': promo_df
            }
            
            self.log('NODE-1', f'Generated {len(sales_df)} sales records, {len(patient_df)} patients', 'SUCCESS')
            return True
            
        except Exception as e:
            self.log('NODE-1', f'Failed: {str(e)}', 'ERROR')
            return False
    
    def node_2_cleaning(self):
        """Node 2: Clean and quality check data"""
        self.log('NODE-2', 'Starting Data Cleaning', 'INFO')
        
        try:
            import pandas as pd
            
            # Load raw data
            data_dir = Path('data/raw')
            sales_df = pd.read_csv(data_dir / 'commercial_sales.csv')
            patient_df = pd.read_csv(data_dir / 'patient_journey.csv')
            promo_df = pd.read_csv(data_dir / 'promotional_spend.csv')
            
            # Clean
            cleaner = DataCleaner(verbose=False)
            sales_clean = cleaner.clean_sales_data(sales_df)
            patient_clean = cleaner.clean_patient_data(patient_df)
            promo_clean = cleaner.clean_promo_data(promo_df)
            
            # Save
            processed_dir = Path('data/processed')
            processed_dir.mkdir(parents=True, exist_ok=True)
            
            sales_clean.to_csv(processed_dir / 'sales_clean.csv', index=False)
            patient_clean.to_csv(processed_dir / 'patient_clean.csv', index=False)
            promo_clean.to_csv(processed_dir / 'promo_clean.csv', index=False)
            
            self.results['cleaned_data'] = {
                'sales': sales_clean,
                'patient': patient_clean,
                'promo': promo_clean
            }
            
            self.log('NODE-2', 'Data cleaning complete', 'SUCCESS')
            return True
            
        except Exception as e:
            self.log('NODE-2', f'Failed: {str(e)}', 'ERROR')
            return False
    
    def node_3_transformation(self):
        """Node 3: KPI calculation and feature engineering"""
        self.log('NODE-3', 'Starting Transformation', 'INFO')
        
        try:
            import pandas as pd
            
            # Load cleaned data
            processed_dir = Path('data/processed')
            sales_df = pd.read_csv(processed_dir / 'sales_clean.csv', parse_dates=['Month'])
            patient_df = pd.read_csv(
                processed_dir / 'patient_clean.csv',
                parse_dates=['diagnosis_date', 'treatment_start_date']
            )
            promo_df = pd.read_csv(processed_dir / 'promo_clean.csv', parse_dates=['Month'])
            
            # Calculate KPIs
            kpi_engine = KPIEngine(verbose=False)
            sales_kpi = kpi_engine.calculate_sales_kpis(sales_df)
            patient_kpi = kpi_engine.calculate_patient_kpis(patient_df)
            
            # Engineer features
            feature_engineer = FeatureEngineer(verbose=False)
            sales_features = feature_engineer.engineer_sales_features(sales_kpi)
            patient_features = feature_engineer.engineer_patient_features(patient_kpi)
            
            # Merge promotional data
            sales_final = sales_features.merge(promo_df, on=['Brand', 'Month'], how='left')
            
            # Save
            sales_final.to_csv(processed_dir / 'sales_transformed.csv', index=False)
            patient_features.to_csv(processed_dir / 'patient_transformed.csv', index=False)
            
            self.results['transformed_data'] = {
                'sales': sales_final,
                'patient': patient_features
            }
            
            self.log('NODE-3', f'Transformation complete: {len(sales_final.columns)} sales features', 'SUCCESS')
            return True
            
        except Exception as e:
            self.log('NODE-3', f'Failed: {str(e)}', 'ERROR')
            return False
    
    def node_4_sales_analysis(self):
        """Node 4: Commercial sales analytics"""
        self.log('NODE-4', 'Starting Sales Analysis', 'INFO')
        
        try:
            import pandas as pd
            
            data_path = Path('data/processed/sales_transformed.csv')
            df = pd.read_csv(data_path, parse_dates=['Month'])
            
            analyzer = SalesAnalyzer(df, output_dir=self.config['output_dir'])
            analyzer.analyze_trends()
            analyzer.analyze_market_share()
            analyzer.analyze_regional_performance()
            analyzer.analyze_competitor_pressure()
            analyzer.analyze_promotional_roi()
            summary = analyzer.create_executive_summary()
            
            self.results['sales_analysis'] = {
                'analyzer': analyzer,
                'summary': summary
            }
            
            self.log('NODE-4', 'Sales analysis complete', 'SUCCESS')
            return True
            
        except Exception as e:
            self.log('NODE-4', f'Failed: {str(e)}', 'ERROR')
            return False
    
    def node_5_patient_analytics(self):
        """Node 5: Patient journey analytics"""
        self.log('NODE-5', 'Starting Patient Analytics', 'INFO')
        
        try:
            import pandas as pd
            
            data_path = Path('data/processed/patient_transformed.csv')
            df = pd.read_csv(data_path, parse_dates=['diagnosis_date', 'treatment_start_date'])
            
            analyzer = PatientAnalyzer(df, output_dir=self.config['output_dir'])
            analyzer.analyze_patient_funnel()
            analyzer.analyze_adherence_distribution()
            analyzer.analyze_time_to_treatment()
            analyzer.perform_survival_analysis()
            analyzer.analyze_risk_segments()
            analyzer.analyze_comorbidity_impact()
            summary = analyzer.create_patient_summary()
            
            self.results['patient_analysis'] = {
                'analyzer': analyzer,
                'summary': summary
            }
            
            self.log('NODE-5', 'Patient analytics complete', 'SUCCESS')
            return True
            
        except Exception as e:
            self.log('NODE-5', f'Failed: {str(e)}', 'ERROR')
            return False
    
    def node_6_forecasting(self):
        """Node 6: Time series forecasting"""
        self.log('NODE-6', 'Starting Forecasting', 'INFO')
        
        try:
            import pandas as pd
            
            data_path = Path('data/processed/sales_transformed.csv')
            df = pd.read_csv(data_path, parse_dates=['Month'])
            
            forecasters = {}
            for brand in self.config['forecasting']['brands']:
                for region in self.config['forecasting']['regions']:
                    key = f"{brand}_{region}"
                    
                    forecaster = ForecastingEngine(
                        df, brand, region,
                        output_dir=self.config['output_dir']
                    )
                    
                    forecaster.forecast_arima()
                    forecaster.forecast_exponential_smoothing()
                    forecaster.forecast_prophet()
                    forecaster.forecast_ml_regression()
                    forecaster.compare_models()
                    forecaster.visualize_forecasts()
                    forecaster.forecast_future(
                        periods=self.config['forecasting']['forecast_periods']
                    )
                    
                    forecasters[key] = forecaster
            
            self.results['forecasting'] = forecasters
            
            self.log('NODE-6', f'Forecasting complete for {len(forecasters)} combinations', 'SUCCESS')
            return True
            
        except Exception as e:
            self.log('NODE-6', f'Failed: {str(e)}', 'ERROR')
            return False
    
    def node_7_ml_models(self):
        """Node 7: Machine learning models"""
        self.log('NODE-7', 'Starting ML Models', 'INFO')
        
        try:
            import pandas as pd
            
            data_path = Path('data/processed/patient_transformed.csv')
            df = pd.read_csv(data_path)
            
            predictor = DiscontinuationPredictor(df, output_dir=self.config['output_dir'])
            predictor.train_logistic_regression()
            predictor.train_random_forest()
            predictor.train_xgboost()
            comparison = predictor.compare_models()
            predictor.visualize_roc_curves()
            predictor.plot_confusion_matrices()
            predictor.analyze_feature_importance()
            predictor.perform_shap_analysis()
            predictor.save_best_model()
            
            self.results['ml_models'] = {
                'predictor': predictor,
                'comparison': comparison
            }
            
            self.log('NODE-7', 'ML models trained successfully', 'SUCCESS')
            return True
            
        except Exception as e:
            self.log('NODE-7', f'Failed: {str(e)}', 'ERROR')
            return False
    
    def node_8_heor_simulation(self):
        """Node 8: HEOR economic simulation"""
        self.log('NODE-8', 'Starting HEOR Simulation', 'INFO')
        
        try:
            import pandas as pd
            
            sales_df = pd.read_csv('data/processed/sales_transformed.csv', parse_dates=['Month'])
            patient_df = pd.read_csv('data/processed/patient_transformed.csv')
            
            simulator = HEORSimulator(
                sales_df, patient_df,
                output_dir=self.config['output_dir']
            )
            
            scenarios = simulator.run_sensitivity_analysis()
            simulator.visualize_scenario_comparison(scenarios)
            summary = simulator.create_executive_summary()
            
            self.results['heor'] = {
                'simulator': simulator,
                'scenarios': scenarios,
                'summary': summary
            }
            
            self.log('NODE-8', 'HEOR simulation complete', 'SUCCESS')
            return True
            
        except Exception as e:
            self.log('NODE-8', f'Failed: {str(e)}', 'ERROR')
            return False
    
    def run_pipeline(self):
        """Execute complete pipeline"""
        self.start_time = time.time()
        
        print("\n" + "=" * 80)
        print("PHARMA ANALYTICS PIPELINE - WORKFLOW ORCHESTRATOR")
        print("=" * 80)
        print(f"\nPipeline Configuration:")
        print(f"  Patients: {self.config['data']['n_patients']:,}")
        print(f"  Sales Months: {self.config['data']['sales_months']}")
        print(f"  Forecast Periods: {self.config['forecasting']['forecast_periods']}")
        print("\n" + "=" * 80)
        
        # Execute pipeline nodes
        nodes = [
            ('Data Ingestion', self.node_1_data_ingestion),
            ('Data Cleaning', self.node_2_cleaning),
            ('Transformation', self.node_3_transformation),
            ('Sales Analysis', self.node_4_sales_analysis),
            ('Patient Analytics', self.node_5_patient_analytics),
            ('Forecasting', self.node_6_forecasting),
            ('ML Models', self.node_7_ml_models),
            ('HEOR Simulation', self.node_8_heor_simulation)
        ]
        
        for i, (name, func) in enumerate(nodes, 1):
            print(f"\n{'─' * 80}")
            print(f"STAGE {i}/8: {name.upper()}")
            print('─' * 80)
            
            success = func()
            
            if not success:
                self.log('PIPELINE', f'Pipeline failed at stage: {name}', 'ERROR')
                return False
        
        # Pipeline complete
        elapsed_time = time.time() - self.start_time
        
        print("\n" + "=" * 80)
        print("PIPELINE EXECUTION COMPLETE")
        print("=" * 80)
        print(f"\nExecution Time: {elapsed_time:.2f} seconds ({elapsed_time/60:.2f} minutes)")
        print(f"Output Directory: {self.config['output_dir']}/")
        
        self.generate_execution_report()
        
        return True
    
    def generate_execution_report(self):
        """Generate pipeline execution report"""
        import pandas as pd
        
        report_path = Path(self.config['output_dir']) / 'pipeline_execution_log.csv'
        log_df = pd.DataFrame(self.execution_log)
        log_df.to_csv(report_path, index=False)
        
        print(f"\nExecution log saved to: {report_path}")


def main():
    """Main execution"""
    
    # Custom configuration (optional)
    config = {
        'data': {
            'n_patients': 10000,
            'sales_months': 36,
            'seed': 42
        },
        'forecasting': {
            'brands': ['BrandX', 'BrandY'],
            'regions': ['Northeast', 'Southeast'],
            'forecast_periods': 12
        },
        'ml': {
            'test_size': 0.2,
            'cv_folds': 5
        },
        'heor': {
            'adherence_improvements': [10, 15, 20],
            'discontinuation_reductions': [15, 20, 25]
        },
        'output_dir': 'dashboards'
    }
    
    # Initialize and run orchestrator
    orchestrator = WorkflowOrchestrator(config)
    success = orchestrator.run_pipeline()
    
    if success:
        print("\n✓ All pipeline stages completed successfully!")
        return orchestrator
    else:
        print("\n✗ Pipeline execution failed. Check logs for details.")
        return None


if __name__ == "__main__":
    orchestrator = main()