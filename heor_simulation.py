"""
HEOR Simulation Module
Health economics outcomes research and scenario simulation
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')


class HEORSimulator:
    """Economic impact simulation engine"""
    
    def __init__(self, sales_df, patient_df, output_dir='dashboards'):
        self.sales_df = sales_df.copy()
        self.patient_df = patient_df.copy()
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize baseline metrics
        self.calculate_baseline_metrics()
    
    def calculate_baseline_metrics(self):
        """Calculate baseline business metrics"""
        print("\n1. Calculating Baseline Metrics...")
        
        # Sales metrics
        self.baseline_trx_monthly = self.sales_df.groupby('Month')['TRx'].sum().mean()
        self.baseline_nrx_monthly = self.sales_df.groupby('Month')['NRx'].sum().mean()
        
        # Patient metrics
        self.baseline_adherence = self.patient_df['adherence_score'].mean()
        self.baseline_discontinuation_rate = self.patient_df['discontinuation_flag'].mean()
        self.total_patients = len(self.patient_df)
        self.persistent_patients = len(self.patient_df[self.patient_df['discontinuation_flag'] == 0])
        
        # Assumptions
        self.avg_script_value = 500  # Average prescription value in $
        self.annual_treatment_cost = 6000  # Annual treatment cost per patient
        
        print(f"   Baseline TRx/month: {self.baseline_trx_monthly:.0f}")
        print(f"   Baseline adherence: {self.baseline_adherence:.2%}")
        print(f"   Baseline discontinuation: {self.baseline_discontinuation_rate:.2%}")
    
    def simulate_adherence_improvement(self, improvement_pct=10):
        """Simulate impact of adherence improvement"""
        print(f"\n2. Simulating {improvement_pct}% Adherence Improvement...")
        
        # Calculate new adherence
        new_adherence = self.baseline_adherence * (1 + improvement_pct/100)
        new_adherence = min(new_adherence, 1.0)
        
        # Estimate impact on discontinuation
        # Assumption: 1% adherence improvement reduces discontinuation by 0.5%
        adherence_delta = new_adherence - self.baseline_adherence
        discontinuation_reduction = adherence_delta * 0.5
        new_discontinuation = max(0, self.baseline_discontinuation_rate - discontinuation_reduction)
        
        # Calculate retained patients
        additional_retained = int(self.total_patients * discontinuation_reduction)
        
        # TRx impact
        # Assumption: Each retained patient generates 12 prescriptions/year
        annual_trx_increase = additional_retained * 12
        monthly_trx_increase = annual_trx_increase / 12
        new_monthly_trx = self.baseline_trx_monthly + monthly_trx_increase
        
        # Revenue impact
        monthly_revenue_increase = monthly_trx_increase * self.avg_script_value
        annual_revenue_increase = monthly_revenue_increase * 12
        
        # Economic value saved
        # Reduced discontinuations mean avoided complications
        cost_of_discontinuation = 2000  # Average additional healthcare cost
        total_cost_savings = additional_retained * cost_of_discontinuation
        
        results = {
            'Scenario': f'Adherence +{improvement_pct}%',
            'New_Adherence': new_adherence,
            'New_Discontinuation_Rate': new_discontinuation,
            'Patients_Retained': additional_retained,
            'Monthly_TRx_Increase': monthly_trx_increase,
            'New_Monthly_TRx': new_monthly_trx,
            'Monthly_Revenue_Increase': monthly_revenue_increase,
            'Annual_Revenue_Increase': annual_revenue_increase,
            'Healthcare_Cost_Savings': total_cost_savings,
            'Total_Economic_Value': annual_revenue_increase + total_cost_savings
        }
        
        print(f"   Patients retained: {additional_retained}")
        print(f"   Annual revenue increase: ${annual_revenue_increase:,.0f}")
        print(f"   Total economic value: ${results['Total_Economic_Value']:,.0f}")
        
        return results
    
    def simulate_discontinuation_reduction(self, reduction_pct=20):
        """Simulate impact of discontinuation reduction"""
        print(f"\n3. Simulating {reduction_pct}% Discontinuation Reduction...")
        
        # Calculate new discontinuation rate
        new_discontinuation = self.baseline_discontinuation_rate * (1 - reduction_pct/100)
        
        # Calculate retained patients
        discontinuation_delta = self.baseline_discontinuation_rate - new_discontinuation
        additional_retained = int(self.total_patients * discontinuation_delta)
        
        # TRx impact
        annual_trx_increase = additional_retained * 12
        monthly_trx_increase = annual_trx_increase / 12
        new_monthly_trx = self.baseline_trx_monthly + monthly_trx_increase
        
        # Revenue impact
        monthly_revenue_increase = monthly_trx_increase * self.avg_script_value
        annual_revenue_increase = monthly_revenue_increase * 12
        
        # Lifetime value of retained patients
        avg_treatment_duration_years = 3
        lifetime_value = additional_retained * self.annual_treatment_cost * avg_treatment_duration_years
        
        results = {
            'Scenario': f'Discontinuation -{reduction_pct}%',
            'New_Discontinuation_Rate': new_discontinuation,
            'Patients_Retained': additional_retained,
            'Monthly_TRx_Increase': monthly_trx_increase,
            'New_Monthly_TRx': new_monthly_trx,
            'Monthly_Revenue_Increase': monthly_revenue_increase,
            'Annual_Revenue_Increase': annual_revenue_increase,
            'Patient_Lifetime_Value': lifetime_value,
            'Total_Economic_Value': lifetime_value
        }
        
        print(f"   Patients retained: {additional_retained}")
        print(f"   Annual revenue increase: ${annual_revenue_increase:,.0f}")
        print(f"   Patient lifetime value: ${lifetime_value:,.0f}")
        
        return results
    
    def simulate_combined_intervention(self, adherence_improvement=10, discontinuation_reduction=20):
        """Simulate combined adherence and discontinuation interventions"""
        print(f"\n4. Simulating Combined Intervention...")
        print(f"   Adherence +{adherence_improvement}%, Discontinuation -{discontinuation_reduction}%")
        
        # Combined effect (additive with diminishing returns)
        adherence_effect = self.simulate_adherence_improvement(adherence_improvement)
        discontinuation_effect = self.simulate_discontinuation_reduction(discontinuation_reduction)
        
        # Combined metrics (avoid double-counting)
        combined_patients_retained = int(
            (adherence_effect['Patients_Retained'] + 
             discontinuation_effect['Patients_Retained']) * 0.85  # 15% overlap
        )
        
        combined_trx_increase = combined_patients_retained * 12 / 12  # Monthly
        combined_monthly_revenue = combined_trx_increase * self.avg_script_value
        combined_annual_revenue = combined_monthly_revenue * 12
        
        # Total economic value
        healthcare_savings = combined_patients_retained * 2000
        lifetime_value = combined_patients_retained * self.annual_treatment_cost * 3
        
        results = {
            'Scenario': 'Combined Intervention',
            'Adherence_Improvement': adherence_improvement,
            'Discontinuation_Reduction': discontinuation_reduction,
            'Patients_Retained': combined_patients_retained,
            'Monthly_TRx_Increase': combined_trx_increase,
            'Annual_Revenue_Increase': combined_annual_revenue,
            'Healthcare_Cost_Savings': healthcare_savings,
            'Patient_Lifetime_Value': lifetime_value,
            'Total_Economic_Value': combined_annual_revenue + healthcare_savings + lifetime_value
        }
        
        print(f"   Combined patients retained: {combined_patients_retained}")
        print(f"   Total economic value: ${results['Total_Economic_Value']:,.0f}")
        
        return results
    
    def run_sensitivity_analysis(self):
        """Run sensitivity analysis across different scenarios"""
        print("\n5. Running Sensitivity Analysis...")
        
        scenarios = []
        
        # Vary adherence improvement
        for improvement in [5, 10, 15, 20, 25]:
            result = self.simulate_adherence_improvement(improvement)
            scenarios.append(result)
        
        # Vary discontinuation reduction
        for reduction in [10, 15, 20, 25, 30]:
            result = self.simulate_discontinuation_reduction(reduction)
            scenarios.append(result)
        
        # Combined scenarios
        for adh_imp in [10, 15, 20]:
            for disc_red in [15, 20, 25]:
                result = self.simulate_combined_intervention(adh_imp, disc_red)
                scenarios.append(result)
        
        df_scenarios = pd.DataFrame(scenarios)
        df_scenarios.to_csv(self.output_dir / 'heor_scenarios.csv', index=False)
        
        print(f"   ✓ Analyzed {len(scenarios)} scenarios")
        
        return df_scenarios
    
    def visualize_scenario_comparison(self, scenarios_df):
        """Create visualization comparing scenarios"""
        print("\n6. Creating Scenario Visualizations...")
        
        # Filter for key scenarios
        key_scenarios = scenarios_df[
            scenarios_df['Scenario'].isin([
                'Adherence +10%',
                'Adherence +20%',
                'Discontinuation -20%',
                'Combined Intervention'
            ])
        ].copy()
        
        # Create subplot
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=(
                'Patients Retained',
                'Annual Revenue Increase',
                'Total Economic Value',
                'Monthly TRx Increase'
            ),
            specs=[[{"type": "bar"}, {"type": "bar"}],
                   [{"type": "bar"}, {"type": "bar"}]]
        )
        
        # Patients retained
        fig.add_trace(
            go.Bar(
                x=key_scenarios['Scenario'],
                y=key_scenarios['Patients_Retained'],
                name='Patients',
                marker_color='lightblue'
            ),
            row=1, col=1
        )
        
        # Revenue increase
        fig.add_trace(
            go.Bar(
                x=key_scenarios['Scenario'],
                y=key_scenarios['Annual_Revenue_Increase'],
                name='Revenue',
                marker_color='lightgreen'
            ),
            row=1, col=2
        )
        
        # Total economic value
        fig.add_trace(
            go.Bar(
                x=key_scenarios['Scenario'],
                y=key_scenarios['Total_Economic_Value'],
                name='Economic Value',
                marker_color='coral'
            ),
            row=2, col=1
        )
        
        # TRx increase
        fig.add_trace(
            go.Bar(
                x=key_scenarios['Scenario'],
                y=key_scenarios['Monthly_TRx_Increase'],
                name='TRx',
                marker_color='orchid'
            ),
            row=2, col=2
        )
        
        fig.update_layout(
            height=800,
            title_text="HEOR Scenario Impact Analysis",
            showlegend=False
        )
        
        fig.write_html(self.output_dir / 'heor_scenario_comparison.html')
        print("   ✓ Scenario comparison visualized")
    
    def create_executive_summary(self):
        """Create executive summary of HEOR analysis"""
        print("\n7. Creating Executive Summary...")
        
        # Run key scenarios
        baseline_10 = self.simulate_adherence_improvement(10)
        baseline_20_disc = self.simulate_discontinuation_reduction(20)
        combined = self.simulate_combined_intervention(15, 20)
        
        summary = {
            'Baseline Metrics': {
                'Monthly TRx': f"{self.baseline_trx_monthly:.0f}",
                'Avg Adherence': f"{self.baseline_adherence:.1%}",
                'Discontinuation Rate': f"{self.baseline_discontinuation_rate:.1%}",
                'Total Patients': self.total_patients
            },
            'Best Case Scenario (Combined 15% Adh + 20% Disc)': {
                'Patients Retained': combined['Patients_Retained'],
                'Annual Revenue Uplift': f"${combined['Annual_Revenue_Increase']:,.0f}",
                'Total Economic Value': f"${combined['Total_Economic_Value']:,.0f}"
            },
            'Moderate Scenario (10% Adherence)': {
                'Patients Retained': baseline_10['Patients_Retained'],
                'Annual Revenue Uplift': f"${baseline_10['Annual_Revenue_Increase']:,.0f}"
            }
        }
        
        summary_df = pd.DataFrame([
            {'Category': 'Baseline', 'Metric': k, 'Value': v}
            for k, v in summary['Baseline Metrics'].items()
        ] + [
            {'Category': 'Best Case', 'Metric': k, 'Value': v}
            for k, v in summary['Best Case Scenario (Combined 15% Adh + 20% Disc)'].items()
        ])
        
        summary_df.to_csv(self.output_dir / 'heor_executive_summary.csv', index=False)
        print("   ✓ Executive summary created")
        
        return summary


def main():
    """Main execution function"""
    
    print("=" * 60)
    print("HEOR SIMULATION MODULE")
    print("=" * 60)
    
    # Load data
    sales_df = pd.read_csv('data/processed/sales_transformed.csv', parse_dates=['Month'])
    patient_df = pd.read_csv('data/processed/patient_transformed.csv')
    
    # Initialize simulator
    simulator = HEORSimulator(sales_df, patient_df)
    
    # Run simulations
    scenarios = simulator.run_sensitivity_analysis()
    simulator.visualize_scenario_comparison(scenarios)
    summary = simulator.create_executive_summary()
    
    print("\n" + "=" * 60)
    print("HEOR SIMULATION COMPLETE")
    print("=" * 60)
    print(f"\nOutputs saved to: {simulator.output_dir}/")
    
    return simulator, scenarios, summary


if __name__ == "__main__":
    simulator, scenarios, summary = main()