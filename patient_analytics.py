"""
Patient Analytics Module
Patient journey, adherence, and survival analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from lifelines import KaplanMeierFitter
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')


class PatientAnalyzer:
    """Patient journey and outcomes analysis"""
    
    def __init__(self, df, output_dir='dashboards'):
        self.df = df.copy()
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.insights = {}
    
    def analyze_patient_funnel(self):
        """Analyze patient drop-off funnel"""
        print("\n1. Analyzing Patient Funnel...")
        
        # Define funnel stages
        total_patients = len(self.df)
        initiated_treatment = len(self.df[self.df['Time_to_Treatment_Days'] <= 90])
        good_adherence = len(self.df[self.df['adherence_score'] >= 0.8])
        persistent = len(self.df[self.df['discontinuation_flag'] == 0])
        
        funnel_data = pd.DataFrame({
            'Stage': ['Diagnosed', 'Initiated Treatment', 'Good Adherence', 'Persistent'],
            'Patients': [total_patients, initiated_treatment, good_adherence, persistent],
            'Percentage': [100, 
                          initiated_treatment/total_patients*100,
                          good_adherence/total_patients*100,
                          persistent/total_patients*100]
        })
        
        # Create funnel chart
        fig = go.Figure(go.Funnel(
            y=funnel_data['Stage'],
            x=funnel_data['Patients'],
            textposition="inside",
            textinfo="value+percent initial",
            marker=dict(color=['#636EFA', '#EF553B', '#00CC96', '#AB63FA'])
        ))
        
        fig.update_layout(
            title='Patient Journey Funnel',
            height=500
        )
        
        fig.write_html(self.output_dir / 'patient_funnel.html')
        
        self.insights['total_patients'] = total_patients
        self.insights['persistence_rate'] = f"{persistent/total_patients*100:.1f}%"
        
        print(f"   ✓ Funnel analysis complete → patient_funnel.html")
        print(f"   Drop-off rate: {(1 - persistent/total_patients)*100:.1f}%")
    
    def analyze_adherence_distribution(self):
        """Analyze adherence patterns"""
        print("\n2. Analyzing Adherence Distribution...")
        
        # Create subplots
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=('Adherence Score Distribution', 'Adherence by Age Group'),
            specs=[[{"type": "histogram"}, {"type": "box"}]]
        )
        
        # Histogram
        fig.add_trace(
            go.Histogram(
                x=self.df['adherence_score'],
                nbinsx=30,
                name='Distribution',
                marker_color='skyblue'
            ),
            row=1, col=1
        )
        
        # Box plot by age group
        for age_group in self.df['age_group'].dropna().unique():
            group_data = self.df[self.df['age_group'] == age_group]['adherence_score']
            fig.add_trace(
                go.Box(
                    y=group_data,
                    name=age_group,
                    boxmean='sd'
                ),
                row=1, col=2
            )
        
        fig.update_xaxes(title_text="Adherence Score", row=1, col=1)
        fig.update_yaxes(title_text="Frequency", row=1, col=1)
        fig.update_xaxes(title_text="Age Group", row=1, col=2)
        fig.update_yaxes(title_text="Adherence Score", row=1, col=2)
        
        fig.update_layout(height=500, showlegend=False, title_text="Adherence Analysis")
        fig.write_html(self.output_dir / 'adherence_distribution.html')
        
        # Calculate statistics
        avg_adherence = self.df['adherence_score'].mean()
        self.insights['avg_adherence'] = f"{avg_adherence:.2f}"
        
        print(f"   ✓ Adherence analysis complete → adherence_distribution.html")
        print(f"   Average adherence: {avg_adherence:.2%}")
    
    def analyze_time_to_treatment(self):
        """Analyze time from diagnosis to treatment"""
        print("\n3. Analyzing Time to Treatment...")
        
        # Create histogram
        fig = go.Figure()
        
        fig.add_trace(go.Histogram(
            x=self.df['Time_to_Treatment_Days'],
            nbinsx=50,
            name='Time to Treatment',
            marker_color='coral'
        ))
        
        # Add median line
        median_days = self.df['Time_to_Treatment_Days'].median()
        fig.add_vline(
            x=median_days,
            line_dash="dash",
            line_color="red",
            annotation_text=f"Median: {median_days:.0f} days"
        )
        
        fig.update_layout(
            title='Time from Diagnosis to Treatment Initiation',
            xaxis_title='Days',
            yaxis_title='Number of Patients',
            height=500
        )
        
        fig.write_html(self.output_dir / 'time_to_treatment.html')
        
        # Statistics by delay category
        delay_stats = self.df.groupby('Treatment_Delay_Category').size()
        self.insights['median_time_to_treatment'] = f"{median_days:.0f} days"
        
        print(f"   ✓ Time-to-treatment analysis complete → time_to_treatment.html")
        print(f"   Median time: {median_days:.0f} days")
    
    def perform_survival_analysis(self):
        """Perform Kaplan-Meier survival analysis"""
        print("\n4. Performing Survival Analysis...")
        
        # Prepare data for survival analysis
        # Event: discontinuation, Time: treatment duration
        T = self.df['Treatment_Duration_Days']
        E = self.df['discontinuation_flag']
        
        # Overall survival curve
        kmf = KaplanMeierFitter()
        kmf.fit(T, E, label='Overall')
        
        # Create figure
        fig = go.Figure()
        
        # Add overall survival curve
        survival_data = kmf.survival_function_
        fig.add_trace(go.Scatter(
            x=survival_data.index,
            y=survival_data['Overall'],
            mode='lines',
            name='Overall',
            line=dict(width=3)
        ))
        
        # Survival by adherence category
        for category in self.df['Adherence_Category'].dropna().unique():
            mask = self.df['Adherence_Category'] == category
            kmf.fit(T[mask], E[mask], label=category)
            survival_data = kmf.survival_function_
            
            fig.add_trace(go.Scatter(
                x=survival_data.index,
                y=survival_data[category],
                mode='lines',
                name=f'Adherence: {category}',
                line=dict(width=2)
            ))
        
        fig.update_layout(
            title='Kaplan-Meier Survival Curves (Treatment Persistence)',
            xaxis_title='Days Since Treatment Start',
            yaxis_title='Persistence Probability',
            height=600,
            hovermode='x unified'
        )
        
        fig.write_html(self.output_dir / 'survival_curves.html')
        
        # Calculate median survival time
        kmf.fit(T, E)
        median_survival = kmf.median_survival_time_
        self.insights['median_persistence'] = f"{median_survival:.0f} days"
        
        print(f"   ✓ Survival analysis complete → survival_curves.html")
        print(f"   Median persistence: {median_survival:.0f} days")
    
    def analyze_risk_segments(self):
        """Analyze patient risk segments"""
        print("\n5. Analyzing Risk Segments...")
        
        # Segment distribution
        segment_counts = self.df['Patient_Segment'].value_counts()
        
        # Create pie chart
        fig = go.Figure(data=[go.Pie(
            labels=segment_counts.index,
            values=segment_counts.values,
            hole=0.3,
            marker=dict(colors=['#2ecc71', '#3498db', '#f39c12', '#e74c3c'])
        )])
        
        fig.update_layout(
            title='Patient Segmentation',
            height=500
        )
        
        fig.write_html(self.output_dir / 'patient_segments.html')
        
        # Risk score distribution by segment
        fig2 = px.box(
            self.df,
            x='Patient_Segment',
            y='Risk_Score',
            color='Patient_Segment',
            title='Risk Score Distribution by Patient Segment'
        )
        
        fig2.write_html(self.output_dir / 'risk_by_segment.html')
        
        # High-risk patients
        high_risk = len(self.df[self.df['Risk_Score'] > 0.7])
        self.insights['high_risk_patients'] = high_risk
        self.insights['high_risk_pct'] = f"{high_risk/len(self.df)*100:.1f}%"
        
        print(f"   ✓ Risk segmentation complete → patient_segments.html")
        print(f"   High-risk patients: {high_risk} ({high_risk/len(self.df)*100:.1f}%)")
    
    def analyze_comorbidity_impact(self):
        """Analyze impact of comorbidities"""
        print("\n6. Analyzing Comorbidity Impact...")
        
        # Discontinuation rate by comorbidity count
        comorbidity_impact = self.df.groupby('comorbidity_count').agg({
            'discontinuation_flag': 'mean',
            'adherence_score': 'mean',
            'patient_id': 'count'
        }).reset_index()
        
        comorbidity_impact.columns = ['Comorbidity_Count', 'Discontinuation_Rate', 
                                      'Avg_Adherence', 'Patient_Count']
        
        # Create subplot
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=('Discontinuation Rate', 'Average Adherence'),
            specs=[[{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        fig.add_trace(
            go.Bar(
                x=comorbidity_impact['Comorbidity_Count'],
                y=comorbidity_impact['Discontinuation_Rate'] * 100,
                name='Discontinuation %',
                marker_color='salmon'
            ),
            row=1, col=1
        )
        
        fig.add_trace(
            go.Bar(
                x=comorbidity_impact['Comorbidity_Count'],
                y=comorbidity_impact['Avg_Adherence'],
                name='Adherence Score',
                marker_color='lightgreen'
            ),
            row=1, col=2
        )
        
        fig.update_xaxes(title_text="Number of Comorbidities", row=1, col=1)
        fig.update_xaxes(title_text="Number of Comorbidities", row=1, col=2)
        fig.update_yaxes(title_text="Discontinuation Rate (%)", row=1, col=1)
        fig.update_yaxes(title_text="Adherence Score", row=1, col=2)
        
        fig.update_layout(height=500, title_text="Comorbidity Impact Analysis", showlegend=False)
        fig.write_html(self.output_dir / 'comorbidity_impact.html')
        
        print(f"   ✓ Comorbidity analysis complete → comorbidity_impact.html")
    
    def create_patient_summary(self):
        """Create patient analytics summary"""
        print("\n7. Creating Patient Summary...")
        
        summary = {
            'Total Patients': len(self.df),
            'Avg Age': self.df['age'].mean(),
            'Female %': (self.df['gender'] == 'F').mean() * 100,
            'Avg Adherence': self.df['adherence_score'].mean(),
            'Discontinuation Rate': self.df['discontinuation_flag'].mean() * 100,
            'Median Time to Treatment (days)': self.df['Time_to_Treatment_Days'].median(),
            'High Risk Patients': len(self.df[self.df['Risk_Score'] > 0.7]),
            'Patients with Comorbidities %': (self.df['comorbidity_count'] > 0).mean() * 100
        }
        
        summary_df = pd.DataFrame(list(summary.items()), columns=['Metric', 'Value'])
        summary_df['Value'] = summary_df['Value'].round(2)
        summary_df.to_csv(self.output_dir / 'patient_summary.csv', index=False)
        
        print(f"   ✓ Patient summary created → patient_summary.csv")
        
        return summary_df
    
    def generate_insights_report(self):
        """Generate insights report"""
        print("\n" + "=" * 60)
        print("KEY PATIENT INSIGHTS")
        print("=" * 60)
        
        for key, value in self.insights.items():
            print(f"   {key.replace('_', ' ').title()}: {value}")


def main():
    """Main execution function"""
    
    print("=" * 60)
    print("PHARMA PATIENT ANALYTICS MODULE")
    print("=" * 60)
    
    # Load transformed data
    data_path = Path('data/processed/patient_transformed.csv')
    df = pd.read_csv(data_path, parse_dates=['diagnosis_date', 'treatment_start_date'])
    
    print(f"\nLoaded {len(df)} patient records from {data_path}")
    
    # Initialize analyzer
    analyzer = PatientAnalyzer(df)
    
    # Run analyses
    analyzer.analyze_patient_funnel()
    analyzer.analyze_adherence_distribution()
    analyzer.analyze_time_to_treatment()
    analyzer.perform_survival_analysis()
    analyzer.analyze_risk_segments()
    analyzer.analyze_comorbidity_impact()
    summary = analyzer.create_patient_summary()
    
    # Generate insights
    analyzer.generate_insights_report()
    
    print("\n" + "=" * 60)
    print("PATIENT ANALYTICS COMPLETE")
    print("=" * 60)
    print(f"\nDashboards saved to: {analyzer.output_dir}/")
    
    return analyzer, summary


if __name__ == "__main__":
    analyzer, summary = main()