"""
Transformations Module
KPI calculations and feature engineering for pharma analytics
"""

import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')


class KPIEngine:
    """Calculate commercial and clinical KPIs"""
    
    def __init__(self, verbose=True):
        self.verbose = verbose
    
    def log(self, message):
        if self.verbose:
            print(f"   {message}")
    
    def calculate_sales_kpis(self, df):
        """Calculate commercial sales KPIs"""
        self.log("Calculating Sales KPIs...")
        df_kpi = df.copy()
        
        # 1. TRx/NRx conversion rate
        df_kpi['NRx_to_TRx_Ratio'] = (df_kpi['NRx'] / df_kpi['TRx'] * 100).round(2)
        
        # 2. Month-over-month growth
        df_kpi = df_kpi.sort_values(['Brand', 'Region', 'Month'])
        df_kpi['TRx_MoM_Growth'] = df_kpi.groupby(['Brand', 'Region'])['TRx'].pct_change() * 100
        df_kpi['NRx_MoM_Growth'] = df_kpi.groupby(['Brand', 'Region'])['NRx'].pct_change() * 100
        
        # 3. Year-over-year growth
        df_kpi['TRx_YoY_Growth'] = df_kpi.groupby(['Brand', 'Region'])['TRx'].pct_change(periods=12) * 100
        
        # 4. Rolling averages (3-month)
        df_kpi['TRx_3M_Avg'] = df_kpi.groupby(['Brand', 'Region'])['TRx'].transform(
            lambda x: x.rolling(window=3, min_periods=1).mean()
        )
        
        # 5. Market position
        df_kpi['Total_Market'] = df_kpi['TRx'] + df_kpi['Competitor_Volume']
        df_kpi['Market_Share_Pct'] = (df_kpi['TRx'] / df_kpi['Total_Market'] * 100).round(2)
        
        # 6. Competitor pressure index (higher = more competition)
        df_kpi['Competitor_Pressure_Index'] = (
            df_kpi['Competitor_Volume'] / df_kpi['TRx']
        ).round(2)
        
        # 7. Cumulative TRx by year
        df_kpi['Year'] = df_kpi['Month'].dt.year
        df_kpi['Cumulative_TRx_YTD'] = df_kpi.groupby(['Brand', 'Region', 'Year'])['TRx'].cumsum()
        
        # 8. Performance categories
        df_kpi['Performance_Category'] = pd.cut(
            df_kpi['TRx_MoM_Growth'].fillna(0),
            bins=[-np.inf, -5, 0, 5, np.inf],
            labels=['Declining', 'Stable-Low', 'Growing', 'High-Growth']
        )
        
        self.log(f"Added {len([c for c in df_kpi.columns if c not in df.columns])} KPI columns")
        
        return df_kpi
    
    def calculate_patient_kpis(self, df):
        """Calculate patient journey KPIs"""
        self.log("Calculating Patient KPIs...")
        df_kpi = df.copy()
        
        # 1. Time to treatment (days)
        df_kpi['Time_to_Treatment_Days'] = (
            df_kpi['treatment_start_date'] - df_kpi['diagnosis_date']
        ).dt.days
        
        # 2. Treatment delay category
        df_kpi['Treatment_Delay_Category'] = pd.cut(
            df_kpi['Time_to_Treatment_Days'],
            bins=[0, 14, 30, 60, np.inf],
            labels=['Immediate', 'Short', 'Moderate', 'Long']
        )
        
        # 3. Adherence categories
        df_kpi['Adherence_Category'] = pd.cut(
            df_kpi['adherence_score'],
            bins=[0, 0.6, 0.8, 1.0],
            labels=['Poor', 'Moderate', 'Good']
        )
        
        # 4. Risk score (composite)
        df_kpi['Risk_Score'] = (
            (1 - df_kpi['adherence_score']) * 0.4 +
            (df_kpi['refill_gaps'] / 20).clip(0, 1) * 0.3 +
            (df_kpi['comorbidity_count'] / 5).clip(0, 1) * 0.2 +
            df_kpi['cost_burden'].map({'Low': 0, 'Medium': 0.5, 'High': 1.0}) * 0.1
        ).round(3)
        
        # 5. Treatment duration (as of last data point)
        max_date = df_kpi['treatment_start_date'].max()
        df_kpi['Treatment_Duration_Days'] = (
            max_date - df_kpi['treatment_start_date']
        ).dt.days
        
        # 6. Patient segment
        conditions = [
            (df_kpi['adherence_score'] >= 0.8) & (df_kpi['comorbidity_count'] <= 1),
            (df_kpi['adherence_score'] >= 0.8) & (df_kpi['comorbidity_count'] > 1),
            (df_kpi['adherence_score'] < 0.8) & (df_kpi['discontinuation_flag'] == 0),
            (df_kpi['adherence_score'] < 0.8) & (df_kpi['discontinuation_flag'] == 1)
        ]
        segments = ['Stable', 'Complex-Adherent', 'At-Risk', 'Lost']
        df_kpi['Patient_Segment'] = np.select(conditions, segments, default='Unknown')
        
        # 7. Refill gap rate
        df_kpi['Refill_Gap_Rate'] = (
            df_kpi['refill_gaps'] / (df_kpi['Treatment_Duration_Days'] / 30).clip(lower=1)
        ).round(2)
        
        self.log(f"Added {len([c for c in df_kpi.columns if c not in df.columns])} KPI columns")
        
        return df_kpi


class FeatureEngineer:
    """Advanced feature engineering for ML models"""
    
    def __init__(self, verbose=True):
        self.verbose = verbose
    
    def log(self, message):
        if self.verbose:
            print(f"   {message}")
    
    def engineer_sales_features(self, df):
        """Engineer features for sales forecasting"""
        self.log("Engineering Sales Features...")
        df_feat = df.copy()
        
        # 1. Lag features
        for lag in [1, 2, 3, 6, 12]:
            df_feat[f'TRx_Lag_{lag}'] = df_feat.groupby(['Brand', 'Region'])['TRx'].shift(lag)
        
        # 2. Rolling statistics
        for window in [3, 6, 12]:
            df_feat[f'TRx_Rolling_Mean_{window}M'] = df_feat.groupby(['Brand', 'Region'])['TRx'].transform(
                lambda x: x.rolling(window=window, min_periods=1).mean()
            )
            df_feat[f'TRx_Rolling_Std_{window}M'] = df_feat.groupby(['Brand', 'Region'])['TRx'].transform(
                lambda x: x.rolling(window=window, min_periods=1).std()
            )
        
        # 3. Time-based features
        df_feat['Month_Num'] = df_feat['Month'].dt.month
        df_feat['Quarter_Num'] = df_feat['Month'].dt.quarter
        df_feat['Is_Q1'] = (df_feat['Quarter_Num'] == 1).astype(int)
        df_feat['Is_Q4'] = (df_feat['Quarter_Num'] == 4).astype(int)
        
        # 4. Trend features
        df_feat['Days_Since_Start'] = (
            df_feat['Month'] - df_feat.groupby(['Brand', 'Region'])['Month'].transform('min')
        ).dt.days
        
        # 5. Cyclical encoding for seasonality
        df_feat['Month_Sin'] = np.sin(2 * np.pi * df_feat['Month_Num'] / 12)
        df_feat['Month_Cos'] = np.cos(2 * np.pi * df_feat['Month_Num'] / 12)
        
        self.log(f"Engineered {len([c for c in df_feat.columns if c not in df.columns])} features")
        
        return df_feat
    
    def engineer_patient_features(self, df):
        """Engineer features for patient discontinuation prediction"""
        self.log("Engineering Patient Features...")
        df_feat = df.copy()
        
        # 1. Adherence-based features
        df_feat['Adherence_Squared'] = df_feat['adherence_score'] ** 2
        df_feat['Adherence_Deviation'] = abs(df_feat['adherence_score'] - 0.85)
        
        # 2. Refill behavior features
        df_feat['Has_Refill_Gaps'] = (df_feat['refill_gaps'] > 0).astype(int)
        df_feat['High_Refill_Gaps'] = (df_feat['refill_gaps'] >= 3).astype(int)
        df_feat['Refill_Gap_Severity'] = df_feat['refill_gaps'] * (1 - df_feat['adherence_score'])
        
        # 3. Demographic features
        df_feat['Is_Senior'] = (df_feat['age'] >= 65).astype(int)
        df_feat['Is_Young'] = (df_feat['age'] < 35).astype(int)
        df_feat['Age_Normalized'] = (df_feat['age'] - df_feat['age'].mean()) / df_feat['age'].std()
        
        # 4. Comorbidity features
        df_feat['Has_Comorbidities'] = (df_feat['comorbidity_count'] > 0).astype(int)
        df_feat['High_Comorbidity_Burden'] = (df_feat['comorbidity_count'] >= 3).astype(int)
        
        # 5. Cost features
        df_feat['High_Cost_Burden'] = (df_feat['cost_burden'] == 'High').astype(int)
        df_feat['Cost_Burden_Numeric'] = df_feat['cost_burden'].map({
            'Low': 0, 'Medium': 1, 'High': 2
        })
        
        # 6. Interaction features
        df_feat['Age_Comorbidity_Interaction'] = df_feat['age'] * df_feat['comorbidity_count']
        df_feat['Adherence_Cost_Interaction'] = df_feat['adherence_score'] * df_feat['Cost_Burden_Numeric']
        df_feat['Risk_Complexity_Score'] = (
            df_feat['refill_gaps'] * df_feat['comorbidity_count'] * (1 - df_feat['adherence_score'])
        )
        
        # 7. Treatment initiation features
        df_feat['Treatment_Delay_Long'] = (df_feat['Time_to_Treatment_Days'] > 60).astype(int)
        df_feat['Treatment_Delay_Normalized'] = (
            df_feat['Time_to_Treatment_Days'] - df_feat['Time_to_Treatment_Days'].mean()
        ) / df_feat['Time_to_Treatment_Days'].std()
        
        self.log(f"Engineered {len([c for c in df_feat.columns if c not in df.columns])} features")
        
        return df_feat


def main():
    """Main execution function"""
    
    print("=" * 60)
    print("PHARMA DATA TRANSFORMATION MODULE")
    print("=" * 60)
    
    # Load cleaned data
    processed_dir = Path('data/processed')
    
    print("\n1. Loading Cleaned Data...")
    sales_df = pd.read_csv(processed_dir / 'sales_clean.csv', parse_dates=['Month'])
    patient_df = pd.read_csv(
        processed_dir / 'patient_clean.csv',
        parse_dates=['diagnosis_date', 'treatment_start_date']
    )
    promo_df = pd.read_csv(processed_dir / 'promo_clean.csv', parse_dates=['Month'])
    print("   ✓ Data loaded successfully")
    
    # Initialize engines
    kpi_engine = KPIEngine(verbose=True)
    feature_engineer = FeatureEngineer(verbose=True)
    
    # Calculate KPIs
    print("\n2. Calculating KPIs...")
    sales_kpi = kpi_engine.calculate_sales_kpis(sales_df)
    patient_kpi = kpi_engine.calculate_patient_kpis(patient_df)
    
    # Engineer features
    print("\n3. Engineering Features...")
    sales_features = feature_engineer.engineer_sales_features(sales_kpi)
    patient_features = feature_engineer.engineer_patient_features(patient_kpi)
    
    # Merge promotional data with sales
    print("\n4. Merging Promotional Data...")
    sales_final = sales_features.merge(
        promo_df,
        on=['Brand', 'Month'],
        how='left'
    )
    print(f"   ✓ Final sales dataset: {sales_final.shape}")
    
    # Save transformed data
    print("\n5. Saving Transformed Data...")
    sales_final.to_csv(processed_dir / 'sales_transformed.csv', index=False)
    patient_features.to_csv(processed_dir / 'patient_transformed.csv', index=False)
    print("   ✓ Transformed data saved")
    
    # Summary statistics
    print("\n" + "=" * 60)
    print("TRANSFORMATION SUMMARY")
    print("=" * 60)
    print(f"\nSales Dataset:")
    print(f"   Total columns: {len(sales_final.columns)}")
    print(f"   Records: {len(sales_final)}")
    print(f"   Date range: {sales_final['Month'].min()} to {sales_final['Month'].max()}")
    
    print(f"\nPatient Dataset:")
    print(f"   Total columns: {len(patient_features.columns)}")
    print(f"   Patients: {len(patient_features)}")
    print(f"   Discontinuation rate: {patient_features['discontinuation_flag'].mean():.1%}")
    
    print("\n" + "=" * 60)
    print("DATA TRANSFORMATION COMPLETE")
    print("=" * 60)
    
    return sales_final, patient_features


if __name__ == "__main__":
    sales_transformed, patient_transformed = main()