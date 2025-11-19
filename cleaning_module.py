"""
Data Cleaning Module
Handles missing values, outliers, and data quality issues
"""

import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')


class DataCleaner:
    """Comprehensive data cleaning for pharma datasets"""
    
    def __init__(self, verbose=True):
        self.verbose = verbose
        self.cleaning_report = {}
    
    def log(self, message):
        """Print message if verbose mode is on"""
        if self.verbose:
            print(f"   {message}")
    
    def clean_sales_data(self, df):
        """Clean commercial sales dataset"""
        self.log("Cleaning Commercial Sales Data...")
        df_clean = df.copy()
        initial_rows = len(df_clean)
        
        # 1. Handle missing values
        missing_before = df_clean.isnull().sum().sum()
        
        # Fill numeric columns with interpolation
        numeric_cols = ['TRx', 'NRx', 'Market_Share', 'Competitor_Volume']
        for col in numeric_cols:
            if df_clean[col].isnull().any():
                df_clean[col] = df_clean.groupby('Brand')[col].transform(
                    lambda x: x.interpolate(method='linear', limit_direction='both')
                )
        
        missing_after = df_clean.isnull().sum().sum()
        self.log(f"Missing values: {missing_before} → {missing_after}")
        
        # 2. Handle outliers using IQR method
        outliers_fixed = 0
        for col in numeric_cols:
            Q1 = df_clean[col].quantile(0.25)
            Q3 = df_clean[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 3 * IQR
            upper_bound = Q3 + 3 * IQR
            
            outliers = (df_clean[col] < lower_bound) | (df_clean[col] > upper_bound)
            outliers_fixed += outliers.sum()
            
            # Cap outliers
            df_clean[col] = df_clean[col].clip(lower=lower_bound, upper=upper_bound)
        
        self.log(f"Outliers capped: {outliers_fixed}")
        
        # 3. Fix inconsistent TRx/NRx (NRx should be <= TRx)
        inconsistent = (df_clean['NRx'] > df_clean['TRx']).sum()
        if inconsistent > 0:
            df_clean.loc[df_clean['NRx'] > df_clean['TRx'], 'NRx'] = \
                df_clean.loc[df_clean['NRx'] > df_clean['TRx'], 'TRx'] * 0.3
            self.log(f"Fixed TRx/NRx inconsistencies: {inconsistent}")
        
        # 4. Ensure Market_Share is between 0-100
        df_clean['Market_Share'] = df_clean['Market_Share'].clip(0, 100)
        
        # 5. Date standardization
        df_clean['Month'] = pd.to_datetime(df_clean['Month'])
        df_clean['Year'] = df_clean['Month'].dt.year
        df_clean['Quarter'] = df_clean['Month'].dt.quarter
        
        # 6. Remove duplicates
        duplicates = df_clean.duplicated(subset=['Month', 'Brand', 'Region']).sum()
        df_clean = df_clean.drop_duplicates(subset=['Month', 'Brand', 'Region'])
        self.log(f"Duplicates removed: {duplicates}")
        
        # 7. Sort by date
        df_clean = df_clean.sort_values(['Brand', 'Region', 'Month']).reset_index(drop=True)
        
        final_rows = len(df_clean)
        self.log(f"Rows: {initial_rows} → {final_rows}")
        
        self.cleaning_report['sales'] = {
            'initial_rows': initial_rows,
            'final_rows': final_rows,
            'missing_fixed': missing_before - missing_after,
            'outliers_fixed': outliers_fixed,
            'duplicates_removed': duplicates
        }
        
        return df_clean
    
    def clean_patient_data(self, df):
        """Clean patient journey dataset"""
        self.log("Cleaning Patient Journey Data...")
        df_clean = df.copy()
        initial_rows = len(df_clean)
        
        # 1. Handle missing values
        missing_before = df_clean.isnull().sum().sum()
        
        # Fill adherence score with median by age group
        if df_clean['adherence_score'].isnull().any():
            df_clean['adherence_score'] = df_clean.groupby('age')['adherence_score'].transform(
                lambda x: x.fillna(x.median())
            )
        
        # Fill refill_gaps with 0
        df_clean['refill_gaps'].fillna(0, inplace=True)
        
        # Fill cost_burden with mode
        if df_clean['cost_burden'].isnull().any():
            mode_cost = df_clean['cost_burden'].mode()[0]
            df_clean['cost_burden'].fillna(mode_cost, inplace=True)
        
        missing_after = df_clean.isnull().sum().sum()
        self.log(f"Missing values: {missing_before} → {missing_after}")
        
        # 2. Date corrections
        df_clean['diagnosis_date'] = pd.to_datetime(df_clean['diagnosis_date'])
        df_clean['treatment_start_date'] = pd.to_datetime(df_clean['treatment_start_date'])
        
        # Fix any cases where treatment starts before diagnosis
        invalid_dates = (df_clean['treatment_start_date'] < df_clean['diagnosis_date']).sum()
        if invalid_dates > 0:
            mask = df_clean['treatment_start_date'] < df_clean['diagnosis_date']
            df_clean.loc[mask, 'treatment_start_date'] = df_clean.loc[mask, 'diagnosis_date'] + \
                                                          pd.Timedelta(days=7)
            self.log(f"Fixed invalid treatment dates: {invalid_dates}")
        
        # 3. Ensure adherence_score is between 0-1
        df_clean['adherence_score'] = df_clean['adherence_score'].clip(0, 1)
        
        # 4. Ensure refill_gaps is non-negative
        df_clean['refill_gaps'] = df_clean['refill_gaps'].clip(lower=0)
        
        # 5. Ensure discontinuation_flag is binary
        df_clean['discontinuation_flag'] = df_clean['discontinuation_flag'].astype(int).clip(0, 1)
        
        # 6. Standardize categorical values
        df_clean['gender'] = df_clean['gender'].str.upper()
        df_clean['cost_burden'] = df_clean['cost_burden'].str.title()
        
        # 7. Clean comorbidities field
        df_clean['comorbidities'] = df_clean['comorbidities'].str.strip()
        df_clean['comorbidity_count'] = df_clean['comorbidities'].apply(
            lambda x: 0 if x == 'None' else len(x.split(','))
        )
        
        # 8. Remove duplicates
        duplicates = df_clean.duplicated(subset=['patient_id']).sum()
        df_clean = df_clean.drop_duplicates(subset=['patient_id'])
        self.log(f"Duplicates removed: {duplicates}")
        
        # 9. Create age groups
        df_clean['age_group'] = pd.cut(
            df_clean['age'],
            bins=[0, 35, 50, 65, 100],
            labels=['<35', '35-50', '51-65', '65+']
        )
        
        final_rows = len(df_clean)
        self.log(f"Rows: {initial_rows} → {final_rows}")
        
        self.cleaning_report['patient'] = {
            'initial_rows': initial_rows,
            'final_rows': final_rows,
            'missing_fixed': missing_before - missing_after,
            'invalid_dates_fixed': invalid_dates,
            'duplicates_removed': duplicates
        }
        
        return df_clean
    
    def clean_promo_data(self, df):
        """Clean promotional spend dataset"""
        self.log("Cleaning Promotional Spend Data...")
        df_clean = df.copy()
        initial_rows = len(df_clean)
        
        # 1. Handle missing values
        missing_before = df_clean.isnull().sum().sum()
        
        # Fill numeric columns with brand-wise median
        numeric_cols = ['Digital_Spend', 'Field_Force_Spend', 'Events', 'ROI']
        for col in numeric_cols:
            if df_clean[col].isnull().any():
                df_clean[col] = df_clean.groupby('Brand')[col].transform(
                    lambda x: x.fillna(x.median())
                )
        
        missing_after = df_clean.isnull().sum().sum()
        self.log(f"Missing values: {missing_before} → {missing_after}")
        
        # 2. Ensure spend values are non-negative
        spend_cols = ['Digital_Spend', 'Field_Force_Spend', 'Events']
        for col in spend_cols:
            negative_count = (df_clean[col] < 0).sum()
            if negative_count > 0:
                df_clean[col] = df_clean[col].abs()
                self.log(f"Fixed negative values in {col}: {negative_count}")
        
        # 3. Handle outliers in ROI
        Q1 = df_clean['ROI'].quantile(0.25)
        Q3 = df_clean['ROI'].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = max(0, Q1 - 2 * IQR)
        upper_bound = Q3 + 2 * IQR
        
        outliers = ((df_clean['ROI'] < lower_bound) | (df_clean['ROI'] > upper_bound)).sum()
        df_clean['ROI'] = df_clean['ROI'].clip(lower=lower_bound, upper=upper_bound)
        self.log(f"ROI outliers capped: {outliers}")
        
        # 4. Date standardization
        df_clean['Month'] = pd.to_datetime(df_clean['Month'])
        
        # 5. Calculate total spend
        df_clean['Total_Spend'] = df_clean['Digital_Spend'] + df_clean['Field_Force_Spend']
        
        # 6. Remove duplicates
        duplicates = df_clean.duplicated(subset=['Brand', 'Month']).sum()
        df_clean = df_clean.drop_duplicates(subset=['Brand', 'Month'])
        self.log(f"Duplicates removed: {duplicates}")
        
        # 7. Sort by date
        df_clean = df_clean.sort_values(['Brand', 'Month']).reset_index(drop=True)
        
        final_rows = len(df_clean)
        self.log(f"Rows: {initial_rows} → {final_rows}")
        
        self.cleaning_report['promo'] = {
            'initial_rows': initial_rows,
            'final_rows': final_rows,
            'missing_fixed': missing_before - missing_after,
            'outliers_fixed': outliers,
            'duplicates_removed': duplicates
        }
        
        return df_clean
    
    def generate_cleaning_report(self):
        """Generate a summary report of cleaning operations"""
        print("\n" + "=" * 60)
        print("DATA CLEANING REPORT")
        print("=" * 60)
        
        for dataset, metrics in self.cleaning_report.items():
            print(f"\n{dataset.upper()} Dataset:")
            for metric, value in metrics.items():
                print(f"   {metric.replace('_', ' ').title()}: {value}")


def main():
    """Main execution function"""
    
    print("=" * 60)
    print("PHARMA DATA CLEANING MODULE")
    print("=" * 60)
    
    # Initialize cleaner
    cleaner = DataCleaner(verbose=True)
    
    # Load raw data
    data_dir = Path('data/raw')
    
    print("\n1. Loading Raw Data...")
    sales_df = pd.read_csv(data_dir / 'commercial_sales.csv')
    patient_df = pd.read_csv(data_dir / 'patient_journey.csv')
    promo_df = pd.read_csv(data_dir / 'promotional_spend.csv')
    print("   ✓ Data loaded successfully")
    
    # Clean datasets
    print("\n2. Cleaning Datasets...")
    sales_clean = cleaner.clean_sales_data(sales_df)
    patient_clean = cleaner.clean_patient_data(patient_df)
    promo_clean = cleaner.clean_promo_data(promo_df)
    
    # Save cleaned data
    print("\n3. Saving Cleaned Data...")
    processed_dir = Path('data/processed')
    processed_dir.mkdir(parents=True, exist_ok=True)
    
    sales_clean.to_csv(processed_dir / 'sales_clean.csv', index=False)
    patient_clean.to_csv(processed_dir / 'patient_clean.csv', index=False)
    promo_clean.to_csv(processed_dir / 'promo_clean.csv', index=False)
    print("   ✓ Cleaned data saved to data/processed/")
    
    # Generate report
    cleaner.generate_cleaning_report()
    
    print("\n" + "=" * 60)
    print("DATA CLEANING COMPLETE")
    print("=" * 60)
    
    return sales_clean, patient_clean, promo_clean


if __name__ == "__main__":
    sales_clean, patient_clean, promo_clean = main()