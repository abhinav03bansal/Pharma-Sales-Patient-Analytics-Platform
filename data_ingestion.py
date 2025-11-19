"""
Data Ingestion Module
Generates synthetic pharma datasets and performs schema validation
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

class PharmaDataGenerator:
    """Generate realistic synthetic pharma datasets"""
    
    def __init__(self, seed=42):
        np.random.seed(seed)
        self.seed = seed
        
    def generate_commercial_sales(self, start_date='2022-01-01', months=36):
        """Generate commercial sales data with realistic patterns"""
        
        brands = ['BrandX', 'BrandY', 'BrandZ']
        molecules = ['Molecule-A', 'Molecule-B', 'Molecule-C']
        regions = ['Northeast', 'Southeast', 'Midwest', 'West', 'Southwest']
        
        dates = pd.date_range(start=start_date, periods=months, freq='MS')
        
        data = []
        for brand, molecule in zip(brands, molecules):
            base_trx = np.random.randint(50000, 150000)
            growth_rate = np.random.uniform(-0.02, 0.05)
            seasonality = np.random.uniform(0.8, 1.2, 12)
            
            for i, date in enumerate(dates):
                month_idx = i % 12
                trend = base_trx * (1 + growth_rate) ** i
                seasonal_factor = seasonality[month_idx]
                noise = np.random.normal(1, 0.1)
                
                trx = int(trend * seasonal_factor * noise)
                nrx = int(trx * np.random.uniform(0.15, 0.35))
                
                # Competitor data
                competitor_volume = int(trx * np.random.uniform(0.5, 2.0))
                total_market = trx + competitor_volume
                market_share = (trx / total_market) * 100
                
                for region in regions:
                    region_factor = np.random.uniform(0.8, 1.2)
                    data.append({
                        'Month': date,
                        'Brand': brand,
                        'Molecule': molecule,
                        'TRx': int(trx * region_factor / len(regions)),
                        'NRx': int(nrx * region_factor / len(regions)),
                        'Market_Share': market_share * region_factor,
                        'Competitor_Volume': int(competitor_volume * region_factor / len(regions)),
                        'Region': region
                    })
        
        df = pd.DataFrame(data)
        return df.sort_values(['Brand', 'Month', 'Region']).reset_index(drop=True)
    
    def generate_patient_journey(self, n_patients=10000):
        """Generate patient journey data with realistic drop-off patterns"""
        
        np.random.seed(self.seed)
        
        data = []
        base_date = datetime(2021, 1, 1)
        
        for patient_id in range(1, n_patients + 1):
            age = np.random.choice(
                [25, 35, 45, 55, 65, 75],
                p=[0.05, 0.15, 0.25, 0.30, 0.20, 0.05]
            )
            gender = np.random.choice(['M', 'F'], p=[0.48, 0.52])
            
            # Diagnosis date
            days_offset = np.random.randint(0, 1095)  # 3 years
            diagnosis_date = base_date + timedelta(days=days_offset)
            
            # Time to treatment (some delays)
            time_to_treatment = np.random.choice(
                [7, 14, 30, 60, 90, 180],
                p=[0.3, 0.25, 0.2, 0.15, 0.07, 0.03]
            )
            treatment_start = diagnosis_date + timedelta(days=time_to_treatment)
            
            # Adherence influenced by age, comorbidities
            comorbidity_count = np.random.choice([0, 1, 2, 3, 4], p=[0.3, 0.35, 0.2, 0.1, 0.05])
            
            base_adherence = 0.85 - (comorbidity_count * 0.05) - (max(0, age - 60) * 0.002)
            adherence_score = np.clip(np.random.normal(base_adherence, 0.15), 0, 1)
            
            # Refill gaps
            refill_gaps = int(np.random.poisson(max(0, (1 - adherence_score) * 10)))
            
            # Cost burden
            cost_burden = np.random.choice(
                ['Low', 'Medium', 'High'],
                p=[0.4, 0.35, 0.25]
            )
            
            # Discontinuation logic
            discontinuation_prob = (
                0.15 + 
                (1 - adherence_score) * 0.3 +
                comorbidity_count * 0.05 +
                (1 if cost_burden == 'High' else 0) * 0.1
            )
            discontinuation_flag = 1 if np.random.random() < discontinuation_prob else 0
            
            # Comorbidities
            comorbidities_list = ['Hypertension', 'Diabetes', 'Depression', 'Obesity', 'Asthma']
            comorbidities = ','.join(
                np.random.choice(comorbidities_list, size=comorbidity_count, replace=False)
            ) if comorbidity_count > 0 else 'None'
            
            data.append({
                'patient_id': f'P{patient_id:05d}',
                'age': age,
                'gender': gender,
                'diagnosis_date': diagnosis_date,
                'treatment_start_date': treatment_start,
                'adherence_score': round(adherence_score, 3),
                'refill_gaps': refill_gaps,
                'discontinuation_flag': discontinuation_flag,
                'cost_burden': cost_burden,
                'comorbidities': comorbidities
            })
        
        return pd.DataFrame(data)
    
    def generate_promotional_spend(self, start_date='2022-01-01', months=36):
        """Generate promotional spend data"""
        
        brands = ['BrandX', 'BrandY', 'BrandZ']
        dates = pd.date_range(start=start_date, periods=months, freq='MS')
        
        data = []
        for brand in brands:
            base_digital = np.random.randint(50000, 200000)
            base_field = np.random.randint(100000, 400000)
            
            for i, date in enumerate(dates):
                # Seasonal spend patterns
                month = date.month
                seasonal_multiplier = 1.2 if month in [1, 9, 10] else 1.0
                
                digital_spend = int(base_digital * seasonal_multiplier * np.random.uniform(0.8, 1.2))
                field_spend = int(base_field * seasonal_multiplier * np.random.uniform(0.8, 1.2))
                events = np.random.randint(5, 25)
                
                # ROI calculation with noise
                base_roi = np.random.uniform(1.5, 3.5)
                roi = round(base_roi * np.random.uniform(0.9, 1.1), 2)
                
                data.append({
                    'Brand': brand,
                    'Month': date,
                    'Digital_Spend': digital_spend,
                    'Field_Force_Spend': field_spend,
                    'Events': events,
                    'ROI': roi
                })
        
        df = pd.DataFrame(data)
        return df.sort_values(['Brand', 'Month']).reset_index(drop=True)


class DataValidator:
    """Validate dataset schemas and quality"""
    
    @staticmethod
    def validate_sales_data(df):
        """Validate commercial sales dataset"""
        required_cols = ['Month', 'Brand', 'Molecule', 'TRx', 'NRx', 
                        'Market_Share', 'Competitor_Volume', 'Region']
        
        missing_cols = set(required_cols) - set(df.columns)
        if missing_cols:
            raise ValueError(f"Missing columns: {missing_cols}")
        
        # Data quality checks
        assert df['TRx'].min() >= 0, "TRx cannot be negative"
        assert df['NRx'].min() >= 0, "NRx cannot be negative"
        assert (df['NRx'] <= df['TRx']).all(), "NRx should be <= TRx"
        assert df['Market_Share'].between(0, 100).all(), "Market share should be 0-100%"
        
        print("✓ Sales data validation passed")
        return True
    
    @staticmethod
    def validate_patient_data(df):
        """Validate patient journey dataset"""
        required_cols = ['patient_id', 'age', 'gender', 'diagnosis_date',
                        'treatment_start_date', 'adherence_score', 'refill_gaps',
                        'discontinuation_flag', 'cost_burden', 'comorbidities']
        
        missing_cols = set(required_cols) - set(df.columns)
        if missing_cols:
            raise ValueError(f"Missing columns: {missing_cols}")
        
        # Data quality checks
        assert df['adherence_score'].between(0, 1).all(), "Adherence must be 0-1"
        assert df['discontinuation_flag'].isin([0, 1]).all(), "Flag must be 0 or 1"
        assert (df['treatment_start_date'] >= df['diagnosis_date']).all(), \
               "Treatment cannot start before diagnosis"
        
        print("✓ Patient data validation passed")
        return True
    
    @staticmethod
    def validate_promo_data(df):
        """Validate promotional spend dataset"""
        required_cols = ['Brand', 'Month', 'Digital_Spend', 
                        'Field_Force_Spend', 'Events', 'ROI']
        
        missing_cols = set(required_cols) - set(df.columns)
        if missing_cols:
            raise ValueError(f"Missing columns: {missing_cols}")
        
        assert df[['Digital_Spend', 'Field_Force_Spend', 'Events']].min().min() >= 0, \
               "Spend values cannot be negative"
        
        print("✓ Promotional data validation passed")
        return True


def main():
    """Main execution function"""
    
    print("=" * 60)
    print("PHARMA DATA INGESTION MODULE")
    print("=" * 60)
    
    # Initialize generator
    generator = PharmaDataGenerator(seed=42)
    
    # Create data directory
    data_dir = Path('data/raw')
    data_dir.mkdir(parents=True, exist_ok=True)
    
    print("\n1. Generating Commercial Sales Data...")
    sales_df = generator.generate_commercial_sales(months=36)
    sales_path = data_dir / 'commercial_sales.csv'
    sales_df.to_csv(sales_path, index=False)
    print(f"   ✓ Generated {len(sales_df)} records → {sales_path}")
    print(f"   Date range: {sales_df['Month'].min()} to {sales_df['Month'].max()}")
    
    print("\n2. Generating Patient Journey Data...")
    patient_df = generator.generate_patient_journey(n_patients=10000)
    patient_path = data_dir / 'patient_journey.csv'
    patient_df.to_csv(patient_path, index=False)
    print(f"   ✓ Generated {len(patient_df)} patients → {patient_path}")
    print(f"   Discontinuation rate: {patient_df['discontinuation_flag'].mean():.1%}")
    
    print("\n3. Generating Promotional Spend Data...")
    promo_df = generator.generate_promotional_spend(months=36)
    promo_path = data_dir / 'promotional_spend.csv'
    promo_df.to_csv(promo_path, index=False)
    print(f"   ✓ Generated {len(promo_df)} records → {promo_path}")
    
    print("\n" + "=" * 60)
    print("VALIDATION CHECKS")
    print("=" * 60)
    
    validator = DataValidator()
    validator.validate_sales_data(sales_df)
    validator.validate_patient_data(patient_df)
    validator.validate_promo_data(promo_df)
    
    print("\n" + "=" * 60)
    print("DATA INGESTION COMPLETE")
    print("=" * 60)
    
    return sales_df, patient_df, promo_df


if __name__ == "__main__":
    sales_df, patient_df, promo_df = main()