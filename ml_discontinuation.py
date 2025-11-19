"""
ML Discontinuation Model
Predict patient discontinuation risk using machine learning
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report
)
import shap

from pathlib import Path
import joblib
import warnings
warnings.filterwarnings('ignore')


class DiscontinuationPredictor:
    """ML model for predicting patient discontinuation"""
    
    def __init__(self, df, output_dir='dashboards'):
        self.df = df.copy()
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.models = {}
        self.results = {}
        
        # Prepare data
        self.prepare_features()
    
    def prepare_features(self):
        """Prepare features for ML model"""
        print("\n1. Preparing Features...")
        
        # Select features
        self.feature_cols = [
            'age', 'adherence_score', 'refill_gaps', 'comorbidity_count',
            'Time_to_Treatment_Days', 'Risk_Score', 
            'Adherence_Squared', 'Adherence_Deviation', 'Has_Refill_Gaps',
            'High_Refill_Gaps', 'Refill_Gap_Severity', 'Is_Senior', 'Is_Young',
            'Has_Comorbidities', 'High_Comorbidity_Burden', 'High_Cost_Burden',
            'Cost_Burden_Numeric', 'Age_Comorbidity_Interaction',
            'Adherence_Cost_Interaction', 'Risk_Complexity_Score',
            'Treatment_Delay_Long'
        ]
        
        # Filter available features
        self.feature_cols = [col for col in self.feature_cols if col in self.df.columns]
        
        # Target variable
        self.target = 'discontinuation_flag'
        
        # Remove rows with missing values
        self.data = self.df[self.feature_cols + [self.target]].copy()
        self.data = self.data.dropna()
        
        print(f"   Features: {len(self.feature_cols)}")
        print(f"   Samples: {len(self.data)}")
        print(f"   Target distribution: {self.data[self.target].value_counts().to_dict()}")
        
        # Split data
        self.X = self.data[self.feature_cols]
        self.y = self.data[self.target]
        
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=0.2, random_state=42, stratify=self.y
        )
        
        # Scale features
        self.scaler = StandardScaler()
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        print(f"   Train: {len(self.X_train)}, Test: {len(self.X_test)}")
    
    def train_logistic_regression(self):
        """Train Logistic Regression model"""
        print("\n2. Training Logistic Regression...")
        
        # Grid search
        param_grid = {
            'C': [0.01, 0.1, 1, 10],
            'penalty': ['l2'],
            'max_iter': [1000]
        }
        
        lr = LogisticRegression(random_state=42)
        grid_search = GridSearchCV(lr, param_grid, cv=5, scoring='roc_auc', n_jobs=-1)
        grid_search.fit(self.X_train_scaled, self.y_train)
        
        best_model = grid_search.best_estimator_
        self.models['LogisticRegression'] = best_model
        
        # Predictions
        y_pred = best_model.predict(self.X_test_scaled)
        y_pred_proba = best_model.predict_proba(self.X_test_scaled)[:, 1]
        
        # Metrics
        metrics = self.calculate_metrics(self.y_test, y_pred, y_pred_proba)
        self.results['LogisticRegression'] = metrics
        
        print(f"   AUC: {metrics['AUC']:.3f}, Accuracy: {metrics['Accuracy']:.3f}")
    
    def train_random_forest(self):
        """Train Random Forest model"""
        print("\n3. Training Random Forest...")
        
        # Grid search
        param_grid = {
            'n_estimators': [100, 200],
            'max_depth': [10, 20, None],
            'min_samples_split': [2, 5],
            'min_samples_leaf': [1, 2]
        }
        
        rf = RandomForestClassifier(random_state=42)
        grid_search = GridSearchCV(rf, param_grid, cv=5, scoring='roc_auc', n_jobs=-1, verbose=0)
        grid_search.fit(self.X_train, self.y_train)
        
        best_model = grid_search.best_estimator_
        self.models['RandomForest'] = best_model
        
        # Predictions
        y_pred = best_model.predict(self.X_test)
        y_pred_proba = best_model.predict_proba(self.X_test)[:, 1]
        
        # Metrics
        metrics = self.calculate_metrics(self.y_test, y_pred, y_pred_proba)
        self.results['RandomForest'] = metrics
        
        print(f"   AUC: {metrics['AUC']:.3f}, Accuracy: {metrics['Accuracy']:.3f}")
    
    def train_xgboost(self):
        """Train XGBoost model"""
        print("\n4. Training XGBoost...")
        
        # Grid search
        param_grid = {
            'n_estimators': [100, 200],
            'max_depth': [3, 5, 7],
            'learning_rate': [0.01, 0.1, 0.3],
            'subsample': [0.8, 1.0]
        }
        
        xgb = XGBClassifier(random_state=42, eval_metric='logloss')
        grid_search = GridSearchCV(xgb, param_grid, cv=5, scoring='roc_auc', n_jobs=-1, verbose=0)
        grid_search.fit(self.X_train, self.y_train)
        
        best_model = grid_search.best_estimator_
        self.models['XGBoost'] = best_model
        
        # Predictions
        y_pred = best_model.predict(self.X_test)
        y_pred_proba = best_model.predict_proba(self.X_test)[:, 1]
        
        # Metrics
        metrics = self.calculate_metrics(self.y_test, y_pred, y_pred_proba)
        self.results['XGBoost'] = metrics
        
        print(f"   AUC: {metrics['AUC']:.3f}, Accuracy: {metrics['Accuracy']:.3f}")
    
    def calculate_metrics(self, y_true, y_pred, y_pred_proba):
        """Calculate all evaluation metrics"""
        return {
            'Accuracy': accuracy_score(y_true, y_pred),
            'Precision': precision_score(y_true, y_pred),
            'Recall': recall_score(y_true, y_pred),
            'F1': f1_score(y_true, y_pred),
            'AUC': roc_auc_score(y_true, y_pred_proba)
        }
    
    def compare_models(self):
        """Compare all models"""
        print("\n5. Comparing Models...")
        
        comparison = pd.DataFrame(self.results).T
        comparison = comparison.sort_values('AUC', ascending=False)
        
        comparison.to_csv(self.output_dir / 'model_comparison.csv')
        
        print("\n   Model Performance:")
        print(comparison.round(3))
        
        return comparison
    
    def visualize_roc_curves(self):
        """Visualize ROC curves for all models"""
        print("\n6. Creating ROC Curves...")
        
        fig = go.Figure()
        
        for model_name, model in self.models.items():
            if model_name == 'LogisticRegression':
                y_pred_proba = model.predict_proba(self.X_test_scaled)[:, 1]
            else:
                y_pred_proba = model.predict_proba(self.X_test)[:, 1]
            
            fpr, tpr, _ = roc_curve(self.y_test, y_pred_proba)
            auc = self.results[model_name]['AUC']
            
            fig.add_trace(go.Scatter(
                x=fpr,
                y=tpr,
                mode='lines',
                name=f'{model_name} (AUC={auc:.3f})',
                line=dict(width=2)
            ))
        
        # Add diagonal
        fig.add_trace(go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode='lines',
            name='Random',
            line=dict(color='gray', dash='dash')
        ))
        
        fig.update_layout(
            title='ROC Curves - Discontinuation Prediction',
            xaxis_title='False Positive Rate',
            yaxis_title='True Positive Rate',
            height=600
        )
        
        fig.write_html(self.output_dir / 'roc_curves.html')
        print("   ✓ ROC curves saved")
    
    def plot_confusion_matrices(self):
        """Plot confusion matrices for all models"""
        print("\n7. Creating Confusion Matrices...")
        
        n_models = len(self.models)
        fig = make_subplots(
            rows=1, cols=n_models,
            subplot_titles=list(self.models.keys()),
            specs=[[{"type": "heatmap"}] * n_models]
        )
        
        for i, (model_name, model) in enumerate(self.models.items(), 1):
            if model_name == 'LogisticRegression':
                y_pred = model.predict(self.X_test_scaled)
            else:
                y_pred = model.predict(self.X_test)
            
            cm = confusion_matrix(self.y_test, y_pred)
            
            fig.add_trace(
                go.Heatmap(
                    z=cm,
                    x=['No Disc', 'Disc'],
                    y=['No Disc', 'Disc'],
                    colorscale='Blues',
                    showscale=(i == n_models),
                    text=cm,
                    texttemplate='%{text}',
                    textfont={"size": 16}
                ),
                row=1, col=i
            )
        
        fig.update_layout(height=400, title_text="Confusion Matrices")
        fig.write_html(self.output_dir / 'confusion_matrices.html')
        print("   ✓ Confusion matrices saved")
    
    def analyze_feature_importance(self):
        """Analyze feature importance for tree-based models"""
        print("\n8. Analyzing Feature Importance...")
        
        # Random Forest importance
        rf_model = self.models.get('RandomForest')
        if rf_model:
            importance_df = pd.DataFrame({
                'Feature': self.feature_cols,
                'Importance': rf_model.feature_importances_
            }).sort_values('Importance', ascending=False).head(15)
            
            fig = px.bar(
                importance_df,
                x='Importance',
                y='Feature',
                orientation='h',
                title='Top 15 Features - Random Forest'
            )
            fig.write_html(self.output_dir / 'feature_importance.html')
            print("   ✓ Feature importance saved")
    
    def perform_shap_analysis(self):
        """Perform SHAP analysis for model interpretability"""
        print("\n9. Performing SHAP Analysis...")
        
        try:
            # Use XGBoost for SHAP
            model = self.models.get('XGBoost')
            if model is None:
                print("   ⚠ XGBoost model not available")
                return
            
            # Create explainer
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(self.X_test)
            
            # Summary plot
            plt.figure(figsize=(12, 8))
            shap.summary_plot(
                shap_values,
                self.X_test,
                feature_names=self.feature_cols,
                show=False
            )
            plt.tight_layout()
            plt.savefig(self.output_dir / 'shap_summary.png', dpi=300, bbox_inches='tight')
            plt.close()
            
            # Feature importance
            plt.figure(figsize=(12, 8))
            shap.summary_plot(
                shap_values,
                self.X_test,
                feature_names=self.feature_cols,
                plot_type='bar',
                show=False
            )
            plt.tight_layout()
            plt.savefig(self.output_dir / 'shap_importance.png', dpi=300, bbox_inches='tight')
            plt.close()
            
            print("   ✓ SHAP analysis complete")
            
        except Exception as e:
            print(f"   ⚠ SHAP analysis failed: {e}")
    
    def save_best_model(self):
        """Save the best performing model"""
        print("\n10. Saving Best Model...")
        
        best_model_name = max(self.results, key=lambda x: self.results[x]['AUC'])
        best_model = self.models[best_model_name]
        
        # Save model
        model_path = self.output_dir / 'best_discontinuation_model.pkl'
        joblib.dump(best_model, model_path)
        
        # Save scaler if needed
        if best_model_name == 'LogisticRegression':
            scaler_path = self.output_dir / 'feature_scaler.pkl'
            joblib.dump(self.scaler, scaler_path)
        
        # Save metadata
        metadata = {
            'model_name': best_model_name,
            'features': self.feature_cols,
            'metrics': self.results[best_model_name],
            'needs_scaling': best_model_name == 'LogisticRegression'
        }
        
        pd.DataFrame([metadata]).to_json(
            self.output_dir / 'model_metadata.json',
            orient='records'
        )
        
        print(f"   ✓ Best model ({best_model_name}) saved")
        print(f"   AUC: {self.results[best_model_name]['AUC']:.3f}")


def main():
    """Main execution function"""
    
    print("=" * 60)
    print("ML DISCONTINUATION PREDICTION MODULE")
    print("=" * 60)
    
    # Load data
    data_path = Path('data/processed/patient_transformed.csv')
    df = pd.read_csv(data_path)
    
    print(f"\nLoaded {len(df)} patient records")
    
    # Initialize predictor
    predictor = DiscontinuationPredictor(df)
    
    # Train models
    predictor.train_logistic_regression()
    predictor.train_random_forest()
    predictor.train_xgboost()
    
    # Analysis
    comparison = predictor.compare_models()
    predictor.visualize_roc_curves()
    predictor.plot_confusion_matrices()
    predictor.analyze_feature_importance()
    predictor.perform_shap_analysis()
    predictor.save_best_model()
    
    print("\n" + "=" * 60)
    print("ML MODEL TRAINING COMPLETE")
    print("=" * 60)
    print(f"\nOutputs saved to: {predictor.output_dir}/")
    
    return predictor, comparison


if __name__ == "__main__":
    predictor, comparison = main()