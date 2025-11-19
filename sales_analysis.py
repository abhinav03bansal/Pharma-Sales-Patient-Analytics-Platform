"""
Sales Analysis Module
Commercial analytics for pharma sales data
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)


class SalesAnalyzer:
    """Comprehensive commercial sales analysis"""
    
    def __init__(self, df, output_dir='dashboards'):
        self.df = df.copy()
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.insights = {}
    
    def analyze_trends(self):
        """Analyze TRx and NRx trends over time"""
        print("\n1. Analyzing Sales Trends...")
        
        # Aggregate by brand and month
        trend_data = self.df.groupby(['Month', 'Brand']).agg({
            'TRx': 'sum',
            'NRx': 'sum'
        }).reset_index()
        
        # Create interactive plot
        fig = make_subplots(
            rows=2, cols=1,
            subplot_titles=('Total Prescriptions (TRx) Trend', 'New Prescriptions (NRx) Trend'),
            vertical_spacing=0.12
        )
        
        for brand in trend_data['Brand'].unique():
            brand_data = trend_data[trend_data['Brand'] == brand]
            
            # TRx
            fig.add_trace(
                go.Scatter(
                    x=brand_data['Month'],
                    y=brand_data['TRx'],
                    name=f'{brand} TRx',
                    mode='lines+markers',
                    line=dict(width=2)
                ),
                row=1, col=1
            )
            
            # NRx
            fig.add_trace(
                go.Scatter(
                    x=brand_data['Month'],
                    y=brand_data['NRx'],
                    name=f'{brand} NRx',
                    mode='lines+markers',
                    line=dict(width=2)
                ),
                row=2, col=1
            )
        
        fig.update_xaxes(title_text="Month", row=2, col=1)
        fig.update_yaxes(title_text="TRx Volume", row=1, col=1)
        fig.update_yaxes(title_text="NRx Volume", row=2, col=1)
        fig.update_layout(height=700, title_text="Sales Trend Analysis")
        
        fig.write_html(self.output_dir / 'sales_trends.html')
        
        # Calculate growth rates
        for brand in self.df['Brand'].unique():
            brand_data = self.df[self.df['Brand'] == brand]
            total_growth = (
                (brand_data['TRx'].iloc[-1] - brand_data['TRx'].iloc[0]) / 
                brand_data['TRx'].iloc[0] * 100
            )
            self.insights[f'{brand}_growth'] = f"{total_growth:.1f}%"
        
        print("   ✓ Trend analysis complete → sales_trends.html")
    
    def analyze_market_share(self):
        """Analyze market share dynamics"""
        print("\n2. Analyzing Market Share...")
        
        # Calculate aggregated market share
        market_data = self.df.groupby(['Month', 'Brand']).agg({
            'TRx': 'sum',
            'Competitor_Volume': 'sum'
        }).reset_index()
        
        market_data['Total_Market'] = market_data['TRx'] + market_data['Competitor_Volume']
        market_data['Market_Share'] = (market_data['TRx'] / market_data['Total_Market'] * 100)
        
        # Create stacked area chart
        fig = go.Figure()
        
        for brand in market_data['Brand'].unique():
            brand_data = market_data[market_data['Brand'] == brand]
            fig.add_trace(go.Scatter(
                x=brand_data['Month'],
                y=brand_data['Market_Share'],
                name=brand,
                mode='lines',
                stackgroup='one',
                line=dict(width=0.5)
            ))
        
        fig.update_layout(
            title='Market Share Evolution',
            xaxis_title='Month',
            yaxis_title='Market Share (%)',
            hovermode='x unified'
        )
        
        fig.write_html(self.output_dir / 'market_share.html')
        
        # Latest market share
        latest_data = market_data[market_data['Month'] == market_data['Month'].max()]
        for _, row in latest_data.iterrows():
            self.insights[f'{row["Brand"]}_market_share'] = f"{row['Market_Share']:.1f}%"
        
        print("   ✓ Market share analysis complete → market_share.html")
    
    def analyze_regional_performance(self):
        """Analyze performance by region"""
        print("\n3. Analyzing Regional Performance...")
        
        # Aggregate by region
        regional_data = self.df.groupby(['Region', 'Brand']).agg({
            'TRx': 'sum',
            'NRx': 'sum'
        }).reset_index()
        
        # Create grouped bar chart
        fig = px.bar(
            regional_data,
            x='Region',
            y='TRx',
            color='Brand',
            barmode='group',
            title='TRx Volume by Region and Brand',
            labels={'TRx': 'Total Prescriptions'}
        )
        
        fig.update_layout(height=500)
        fig.write_html(self.output_dir / 'regional_performance.html')
        
        # Best performing region per brand
        for brand in regional_data['Brand'].unique():
            brand_data = regional_data[regional_data['Brand'] == brand]
            best_region = brand_data.loc[brand_data['TRx'].idxmax(), 'Region']
            self.insights[f'{brand}_best_region'] = best_region
        
        print("   ✓ Regional analysis complete → regional_performance.html")
    
    def analyze_competitor_pressure(self):
        """Analyze competitive landscape"""
        print("\n4. Analyzing Competitor Pressure...")
        
        # Calculate competitor pressure index
        comp_data = self.df.groupby(['Month', 'Brand']).agg({
            'TRx': 'sum',
            'Competitor_Volume': 'sum'
        }).reset_index()
        
        comp_data['Pressure_Index'] = comp_data['Competitor_Volume'] / comp_data['TRx']
        
        # Create line chart
        fig = go.Figure()
        
        for brand in comp_data['Brand'].unique():
            brand_data = comp_data[comp_data['Brand'] == brand]
            fig.add_trace(go.Scatter(
                x=brand_data['Month'],
                y=brand_data['Pressure_Index'],
                name=brand,
                mode='lines+markers'
            ))
        
        fig.update_layout(
            title='Competitor Pressure Index Over Time',
            xaxis_title='Month',
            yaxis_title='Pressure Index (Competitor Vol / TRx)',
            hovermode='x unified'
        )
        
        fig.write_html(self.output_dir / 'competitor_pressure.html')
        
        print("   ✓ Competitor analysis complete → competitor_pressure.html")
    
    def analyze_promotional_roi(self):
        """Analyze promotional spend ROI"""
        print("\n5. Analyzing Promotional ROI...")
        
        # Filter data with promotional info
        promo_data = self.df[self.df['ROI'].notna()].copy()
        
        if len(promo_data) == 0:
            print("   ⚠ No promotional data available")
            return
        
        # Aggregate by brand
        roi_summary = promo_data.groupby('Brand').agg({
            'Digital_Spend': 'sum',
            'Field_Force_Spend': 'sum',
            'ROI': 'mean',
            'TRx': 'sum'
        }).reset_index()
        
        roi_summary['Total_Spend'] = (
            roi_summary['Digital_Spend'] + roi_summary['Field_Force_Spend']
        )
        roi_summary['Spend_Efficiency'] = roi_summary['TRx'] / roi_summary['Total_Spend']
        
        # Create subplot
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=('Average ROI by Brand', 'Spend Efficiency'),
            specs=[[{"type": "bar"}, {"type": "bar"}]]
        )
        
        fig.add_trace(
            go.Bar(
                x=roi_summary['Brand'],
                y=roi_summary['ROI'],
                name='Avg ROI',
                marker_color='lightblue'
            ),
            row=1, col=1
        )
        
        fig.add_trace(
            go.Bar(
                x=roi_summary['Brand'],
                y=roi_summary['Spend_Efficiency'],
                name='TRx per $',
                marker_color='lightgreen'
            ),
            row=1, col=2
        )
        
        fig.update_layout(height=500, title_text="Promotional ROI Analysis")
        fig.write_html(self.output_dir / 'promotional_roi.html')
        
        for _, row in roi_summary.iterrows():
            self.insights[f'{row["Brand"]}_avg_roi'] = f"{row['ROI']:.2f}x"
        
        print("   ✓ ROI analysis complete → promotional_roi.html")
    
    def create_executive_summary(self):
        """Create executive summary table"""
        print("\n6. Creating Executive Summary...")
        
        # Aggregate metrics by brand
        summary = self.df.groupby('Brand').agg({
            'TRx': ['sum', 'mean'],
            'NRx': ['sum', 'mean'],
            'Market_Share_Pct': 'mean',
            'TRx_MoM_Growth': 'mean'
        }).reset_index()
        
        summary.columns = ['Brand', 'Total_TRx', 'Avg_Monthly_TRx', 
                          'Total_NRx', 'Avg_Monthly_NRx', 
                          'Avg_Market_Share', 'Avg_MoM_Growth']
        
        # Round values
        for col in summary.columns:
            if col != 'Brand':
                summary[col] = summary[col].round(2)
        
        # Save summary
        summary.to_csv(self.output_dir / 'executive_summary.csv', index=False)
        
        print("   ✓ Executive summary created → executive_summary.csv")
        
        return summary
    
    def generate_insights_report(self):
        """Generate insights report"""
        print("\n" + "=" * 60)
        print("KEY INSIGHTS")
        print("=" * 60)
        
        for key, value in self.insights.items():
            print(f"   {key.replace('_', ' ').title()}: {value}")


def main():
    """Main execution function"""
    
    print("=" * 60)
    print("PHARMA SALES ANALYSIS MODULE")
    print("=" * 60)
    
    # Load transformed data
    data_path = Path('data/processed/sales_transformed.csv')
    df = pd.read_csv(data_path, parse_dates=['Month'])
    
    print(f"\nLoaded {len(df)} records from {data_path}")
    
    # Initialize analyzer
    analyzer = SalesAnalyzer(df)
    
    # Run analyses
    analyzer.analyze_trends()
    analyzer.analyze_market_share()
    analyzer.analyze_regional_performance()
    analyzer.analyze_competitor_pressure()
    analyzer.analyze_promotional_roi()
    summary = analyzer.create_executive_summary()
    
    # Generate insights
    analyzer.generate_insights_report()
    
    print("\n" + "=" * 60)
    print("SALES ANALYSIS COMPLETE")
    print("=" * 60)
    print(f"\nDashboards saved to: {analyzer.output_dir}/")
    
    return analyzer, summary


if __name__ == "__main__":
    analyzer, summary = main()