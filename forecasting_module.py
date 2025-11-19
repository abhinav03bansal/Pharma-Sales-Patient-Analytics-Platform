"""
Forecasting Module
Multiple time series forecasting models with comparison
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from prophet import Prophet
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error, r2_score
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')


class ForecastingEngine:
    """Multi-model forecasting engine"""
    
    def __init__(self, df, brand, region, output_dir='dashboards'):
        self.df = df.copy()
        self.brand = brand
        self.region = region
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Prepare data
        self.prepare_data()
        self.results = {}
    
    def prepare_data(self):
        """Prepare time series data"""
        # Filter for specific brand and region
        mask = (self.df['Brand'] == self.brand) & (self.df['Region'] == self.region)
        self.ts_data = self.df[mask].copy()
        self.ts_data = self.ts_data.sort_values('Month')
        
        # Set index
        self.ts_data.set_index('Month', inplace=True)
        
        # Split train/test (80/20)
        split_idx = int(len(self.ts_data) * 0.8)
        self.train = self.ts_data.iloc[:split_idx]
        self.test = self.ts_data.iloc[split_idx:]
        
        print(f"\nPrepared data for {self.brand} - {self.region}")
        print(f"   Train: {len(self.train)} months")
        print(f"   Test: {len(self.test)} months")
    
    def forecast_arima(self, order=(1, 1, 1)):
        """ARIMA forecasting"""
        print("\n1. Running ARIMA Model...")
        
        try:
            # Fit model
            model = ARIMA(self.train['TRx'], order=order)
            fitted_model = model.fit()
            
            # Forecast
            forecast = fitted_model.forecast(steps=len(self.test))
            
            # Calculate metrics
            mape = mean_absolute_percentage_error(self.test['TRx'], forecast)
            rmse = np.sqrt(mean_squared_error(self.test['TRx'], forecast))
            
            self.results['ARIMA'] = {
                'predictions': forecast,
                'MAPE': mape,
                'RMSE': rmse,
                'model': fitted_model
            }
            
            print(f"   MAPE: {mape:.2%}")
            print(f"   RMSE: {rmse:.0f}")
            
        except Exception as e:
            print(f"   ⚠ ARIMA failed: {e}")
            self.results['ARIMA'] = None
    
    def forecast_exponential_smoothing(self):
        """Exponential Smoothing forecasting"""
        print("\n2. Running Exponential Smoothing...")
        
        try:
            # Fit model with trend and seasonal components
            model = ExponentialSmoothing(
                self.train['TRx'],
                trend='add',
                seasonal='add',
                seasonal_periods=12
            )
            fitted_model = model.fit()
            
            # Forecast
            forecast = fitted_model.forecast(steps=len(self.test))
            
            # Calculate metrics
            mape = mean_absolute_percentage_error(self.test['TRx'], forecast)
            rmse = np.sqrt(mean_squared_error(self.test['TRx'], forecast))
            
            self.results['ExpSmoothing'] = {
                'predictions': forecast,
                'MAPE': mape,
                'RMSE': rmse,
                'model': fitted_model
            }
            
            print(f"   MAPE: {mape:.2%}")
            print(f"   RMSE: {rmse:.0f}")
            
        except Exception as e:
            print(f"   ⚠ Exponential Smoothing failed: {e}")
            self.results['ExpSmoothing'] = None
    
    def forecast_prophet(self):
        """Prophet forecasting"""
        print("\n3. Running Prophet Model...")
        
        try:
            # Prepare data for Prophet
            prophet_data = self.train.reset_index()[['Month', 'TRx']]
            prophet_data.columns = ['ds', 'y']
            
            # Fit model
            model = Prophet(
                yearly_seasonality=True,
                weekly_seasonality=False,
                daily_seasonality=False
            )
            model.fit(prophet_data)
            
            # Create future dataframe
            future = pd.DataFrame({'ds': self.test.index})
            forecast = model.predict(future)
            
            # Extract predictions
            predictions = forecast['yhat'].values
            
            # Calculate metrics
            mape = mean_absolute_percentage_error(self.test['TRx'], predictions)
            rmse = np.sqrt(mean_squared_error(self.test['TRx'], predictions))
            
            self.results['Prophet'] = {
                'predictions': pd.Series(predictions, index=self.test.index),
                'MAPE': mape,
                'RMSE': rmse,
                'model': model,
                'forecast_df': forecast
            }
            
            print(f"   MAPE: {mape:.2%}")
            print(f"   RMSE: {rmse:.0f}")
            
        except Exception as e:
            print(f"   ⚠ Prophet failed: {e}")
            self.results['Prophet'] = None
    
    def forecast_ml_regression(self):
        """Machine Learning regression forecasting"""
        print("\n4. Running ML Regression Models...")
        
        try:
            # Feature engineering
            features = []
            for lag in [1, 2, 3, 6, 12]:
                col_name = f'TRx_Lag_{lag}'
                if col_name in self.train.columns:
                    features.append(col_name)
            
            for window in [3, 6, 12]:
                col_name = f'TRx_Rolling_Mean_{window}M'
                if col_name in self.train.columns:
                    features.append(col_name)
            
            # Add time features if available
            if 'Month_Sin' in self.train.columns:
                features.extend(['Month_Sin', 'Month_Cos'])
            
            if not features:
                print("   ⚠ No features available for ML model")
                return
            
            # Prepare data
            X_train = self.train[features].fillna(method='ffill').fillna(0)
            y_train = self.train['TRx']
            X_test = self.test[features].fillna(method='ffill').fillna(0)
            y_test = self.test['TRx']
            
            # Gradient Boosting
            gb_model = GradientBoostingRegressor(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=3,
                random_state=42
            )
            gb_model.fit(X_train, y_train)
            gb_predictions = gb_model.predict(X_test)
            
            # Calculate metrics
            mape = mean_absolute_percentage_error(y_test, gb_predictions)
            rmse = np.sqrt(mean_squared_error(y_test, gb_predictions))
            
            self.results['ML_GradientBoosting'] = {
                'predictions': pd.Series(gb_predictions, index=self.test.index),
                'MAPE': mape,
                'RMSE': rmse,
                'model': gb_model,
                'features': features
            }
            
            print(f"   Gradient Boosting - MAPE: {mape:.2%}, RMSE: {rmse:.0f}")
            
        except Exception as e:
            print(f"   ⚠ ML Regression failed: {e}")
            self.results['ML_GradientBoosting'] = None
    
    def compare_models(self):
        """Compare all forecasting models"""
        print("\n5. Comparing Models...")
        
        comparison = []
        for model_name, result in self.results.items():
            if result is not None:
                comparison.append({
                    'Model': model_name,
                    'MAPE': result['MAPE'],
                    'RMSE': result['RMSE']
                })
        
        comparison_df = pd.DataFrame(comparison)
        comparison_df = comparison_df.sort_values('MAPE')
        
        # Save comparison
        comparison_df.to_csv(
            self.output_dir / f'forecast_comparison_{self.brand}_{self.region}.csv',
            index=False
        )
        
        print("\n   Model Performance Ranking (by MAPE):")
        for _, row in comparison_df.iterrows():
            print(f"   {row['Model']}: MAPE={row['MAPE']:.2%}, RMSE={row['RMSE']:.0f}")
        
        return comparison_df
    
    def visualize_forecasts(self):
        """Create visualization of all forecasts"""
        print("\n6. Creating Forecast Visualizations...")
        
        fig = go.Figure()
        
        # Actual train data
        fig.add_trace(go.Scatter(
            x=self.train.index,
            y=self.train['TRx'],
            mode='lines',
            name='Training Data',
            line=dict(color='blue', width=2)
        ))
        
        # Actual test data
        fig.add_trace(go.Scatter(
            x=self.test.index,
            y=self.test['TRx'],
            mode='lines',
            name='Actual (Test)',
            line=dict(color='black', width=3)
        ))
        
        # Forecasts
        colors = ['red', 'green', 'orange', 'purple', 'brown']
        for i, (model_name, result) in enumerate(self.results.items()):
            if result is not None:
                fig.add_trace(go.Scatter(
                    x=self.test.index,
                    y=result['predictions'],
                    mode='lines+markers',
                    name=f'{model_name} (MAPE: {result["MAPE"]:.2%})',
                    line=dict(color=colors[i % len(colors)], width=2, dash='dash')
                ))
        
        fig.update_layout(
            title=f'TRx Forecast Comparison - {self.brand} ({self.region})',
            xaxis_title='Month',
            yaxis_title='TRx Volume',
            height=600,
            hovermode='x unified',
            legend=dict(orientation='v', yanchor='top', y=0.99, xanchor='left', x=0.01)
        )
        
        fig.write_html(
            self.output_dir / f'forecast_comparison_{self.brand}_{self.region}.html'
        )
        
        print(f"   ✓ Visualization saved")
    
    def forecast_future(self, periods=12, model_name='Prophet'):
        """Forecast future periods using best model"""
        print(f"\n7. Forecasting {periods} months ahead using {model_name}...")
        
        result = self.results.get(model_name)
        if result is None:
            print(f"   ⚠ Model {model_name} not available")
            return None
        
        try:
            if model_name == 'Prophet':
                # Create future dates
                last_date = self.ts_data.index[-1]
                future_dates = pd.date_range(
                    start=last_date + pd.DateOffset(months=1),
                    periods=periods,
                    freq='MS'
                )
                future_df = pd.DataFrame({'ds': future_dates})
                
                # Predict
                forecast = result['model'].predict(future_df)
                future_forecast = pd.Series(
                    forecast['yhat'].values,
                    index=future_dates,
                    name='Forecast'
                )
                
            elif model_name in ['ARIMA', 'ExpSmoothing']:
                future_forecast = result['model'].forecast(steps=periods)
                
            else:
                print(f"   ⚠ Future forecasting not implemented for {model_name}")
                return None
            
            # Create visualization
            fig = go.Figure()
            
            # Historical data
            fig.add_trace(go.Scatter(
                x=self.ts_data.index,
                y=self.ts_data['TRx'],
                mode='lines',
                name='Historical',
                line=dict(color='blue', width=2)
            ))
            
            # Future forecast
            fig.add_trace(go.Scatter(
                x=future_forecast.index,
                y=future_forecast.values,
                mode='lines+markers',
                name='Forecast',
                line=dict(color='red', width=2, dash='dash')
            ))
            
            fig.update_layout(
                title=f'{periods}-Month TRx Forecast - {self.brand} ({self.region})',
                xaxis_title='Month',
                yaxis_title='TRx Volume',
                height=600,
                hovermode='x unified'
            )
            
            fig.write_html(
                self.output_dir / f'future_forecast_{self.brand}_{self.region}.html'
            )
            
            print(f"   ✓ Future forecast complete")
            return future_forecast
            
        except Exception as e:
            print(f"   ⚠ Future forecasting failed: {e}")
            return None


def main():
    """Main execution function"""
    
    print("=" * 60)
    print("PHARMA FORECASTING MODULE")
    print("=" * 60)
    
    # Load data
    data_path = Path('data/processed/sales_transformed.csv')
    df = pd.read_csv(data_path, parse_dates=['Month'])
    
    # Run forecasting for each brand-region combination
    forecasters = {}
    comparisons = []
    
    for brand in df['Brand'].unique():
        for region in df['Region'].unique()[:2]:  # Limit to 2 regions for demo
            print("\n" + "=" * 60)
            print(f"FORECASTING: {brand} - {region}")
            print("=" * 60)
            
            forecaster = ForecastingEngine(df, brand, region)
            
            # Run all models
            forecaster.forecast_arima()
            forecaster.forecast_exponential_smoothing()
            forecaster.forecast_prophet()
            forecaster.forecast_ml_regression()
            
            # Compare and visualize
            comparison = forecaster.compare_models()
            comparison['Brand'] = brand
            comparison['Region'] = region
            comparisons.append(comparison)
            
            forecaster.visualize_forecasts()
            
            # Forecast future
            forecaster.forecast_future(periods=12)
            
            forecasters[f"{brand}_{region}"] = forecaster
    
    # Consolidate comparisons
    all_comparisons = pd.concat(comparisons, ignore_index=True)
    all_comparisons.to_csv('dashboards/all_forecast_comparisons.csv', index=False)
    
    print("\n" + "=" * 60)
    print("FORECASTING COMPLETE")
    print("=" * 60)
    print(f"\nForecasts saved to: dashboards/")
    
    return forecasters, all_comparisons


if __name__ == "__main__":
    forecasters, comparisons = main()