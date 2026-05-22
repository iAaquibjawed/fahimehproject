"""
Machine Learning Model Training Pipeline
Trains 3 production-ready models with hyperparameter tuning
Target: >80% accuracy
"""

import pandas as pd
import numpy as np
import pickle
import sqlite3
import os
from datetime import datetime
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, classification_report, confusion_matrix,
                             mean_absolute_error, mean_squared_error, r2_score)
import warnings
warnings.filterwarnings('ignore')

class MedicalModelTrainer:
    def __init__(self, data_dir: str = "medical_data"):
        self.data_dir = data_dir
        self.db_path = os.path.join(data_dir, "medical_database.db")
        self.models_dir = os.path.join(data_dir, "models")
        self.reports_dir = os.path.join(data_dir, "reports")
        os.makedirs(self.models_dir, exist_ok=True)
        os.makedirs(self.reports_dir, exist_ok=True)

        self.label_encoders = {}
        self.scalers = {}

    def load_training_data(self) -> tuple:
        """Load training datasets from database"""
        print("=" * 60)
        print("LOADING TRAINING DATA FROM DATABASE")
        print("=" * 60)

        conn = sqlite3.connect(self.db_path)

        # Load datasets
        interaction_df = pd.read_sql_query("SELECT * FROM drug_interactions_train", conn)
        disease_df = pd.read_sql_query("SELECT * FROM disease_prediction_train", conn)
        demand_df = pd.read_sql_query("SELECT * FROM medication_demand_train", conn)

        conn.close()

        print(f"✓ Drug Interaction data: {len(interaction_df)} records")
        print(f"✓ Disease Prediction data: {len(disease_df)} records")
        print(f"✓ Medication Demand data: {len(demand_df)} records")

        return interaction_df, disease_df, demand_df

    def train_drug_interaction_model(self, df: pd.DataFrame) -> dict:
        """Train Drug Interaction Model (Random Forest Classifier)"""
        print("\n" + "=" * 70)
        print("TRAINING MODEL 1: DRUG INTERACTION CLASSIFIER")
        print("=" * 70)

        # Prepare features
        feature_cols = ['patient_age', 'num_drugs', 'year']
        categorical_cols = ['drug_name', 'reaction', 'patient_sex']

        # Encode categorical variables
        df_encoded = df.copy()
        for col in categorical_cols:
            le = LabelEncoder()
            df_encoded[col + '_encoded'] = le.fit_transform(df_encoded[col].astype(str))
            self.label_encoders[f'interaction_{col}'] = le
            feature_cols.append(col + '_encoded')

        X = df_encoded[feature_cols]
        y = df_encoded['has_interaction']

        print(f"\nFeatures: {len(feature_cols)}")
        print(f"Samples: {len(X)}")
        print(f"Positive class ratio: {y.mean():.2%}")

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        self.scalers['interaction'] = scaler

        # Hyperparameter tuning
        print("\nPerforming hyperparameter tuning...")
        param_grid = {
            'n_estimators': [100, 200, 300],
            'max_depth': [10, 20, 30, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
            'max_features': ['sqrt', 'log2']
        }

        rf_base = RandomForestClassifier(random_state=42, n_jobs=-1)
        grid_search = GridSearchCV(
            rf_base, param_grid, cv=5, scoring='accuracy',
            n_jobs=-1, verbose=1
        )
        grid_search.fit(X_train_scaled, y_train)

        # Best model
        best_model = grid_search.best_estimator_
        print(f"\nBest parameters: {grid_search.best_params_}")

        # Cross-validation
        cv_scores = cross_val_score(best_model, X_train_scaled, y_train, cv=5, scoring='accuracy')
        print(f"Cross-validation accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

        # Predictions
        y_pred = best_model.predict(X_test_scaled)

        # Metrics
        metrics = {
            'model_name': 'Drug Interaction Classifier',
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1_score': f1_score(y_test, y_pred),
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'best_params': grid_search.best_params_,
            'feature_importance': dict(zip(feature_cols, best_model.feature_importances_)),
            'classification_report': classification_report(y_test, y_pred),
            'confusion_matrix': confusion_matrix(y_test, y_pred).tolist()
        }

        print(f"\n{'='*50}")
        print("PERFORMANCE METRICS:")
        print(f"{'='*50}")
        print(f"Accuracy:  {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall:    {metrics['recall']:.4f}")
        print(f"F1-Score:  {metrics['f1_score']:.4f}")
        print(f"{'='*50}")

        # Save model
        model_path = os.path.join(self.models_dir, 'drug_interaction_model.pkl')
        with open(model_path, 'wb') as f:
            pickle.dump(best_model, f)
        print(f"\n✓ Model saved: {model_path}")

        return metrics

    def train_disease_prediction_model(self, df: pd.DataFrame) -> dict:
        """Train Disease Prediction Model (Random Forest Classifier)"""
        print("\n" + "=" * 70)
        print("TRAINING MODEL 2: DISEASE PREDICTION CLASSIFIER")
        print("=" * 70)

        # Prepare features
        feature_cols = ['patient_age', 'is_serious', 'year']
        categorical_cols = ['drug_name', 'patient_sex']

        # Encode categorical variables
        df_encoded = df.copy()
        for col in categorical_cols:
            le = LabelEncoder()
            df_encoded[col + '_encoded'] = le.fit_transform(df_encoded[col].astype(str))
            self.label_encoders[f'disease_{col}'] = le
            feature_cols.append(col + '_encoded')

        # Encode target (reaction/disease)
        le_target = LabelEncoder()
        y = le_target.fit_transform(df_encoded['reaction'].astype(str))
        self.label_encoders['disease_target'] = le_target

        X = df_encoded[feature_cols]

        print(f"\nFeatures: {len(feature_cols)}")
        print(f"Samples: {len(X)}")
        print(f"Disease classes: {len(le_target.classes_)}")

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        self.scalers['disease'] = scaler

        # Hyperparameter tuning
        print("\nPerforming hyperparameter tuning...")
        param_grid = {
            'n_estimators': [100, 200],
            'max_depth': [20, 30, None],
            'min_samples_split': [2, 5],
            'min_samples_leaf': [1, 2],
            'max_features': ['sqrt']
        }

        rf_base = RandomForestClassifier(random_state=42, n_jobs=-1)
        grid_search = GridSearchCV(
            rf_base, param_grid, cv=3, scoring='accuracy',
            n_jobs=-1, verbose=1
        )
        grid_search.fit(X_train_scaled, y_train)

        # Best model
        best_model = grid_search.best_estimator_
        print(f"\nBest parameters: {grid_search.best_params_}")

        # Cross-validation
        cv_scores = cross_val_score(best_model, X_train_scaled, y_train, cv=3, scoring='accuracy')
        print(f"Cross-validation accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

        # Predictions
        y_pred = best_model.predict(X_test_scaled)

        # Metrics
        metrics = {
            'model_name': 'Disease Prediction Classifier',
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, average='weighted'),
            'recall': recall_score(y_test, y_pred, average='weighted'),
            'f1_score': f1_score(y_test, y_pred, average='weighted'),
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'best_params': grid_search.best_params_,
            'feature_importance': dict(zip(feature_cols, best_model.feature_importances_)),
            'num_classes': len(le_target.classes_),
            'classification_report': classification_report(y_test, y_pred,
                                                          target_names=le_target.classes_[:10])
        }

        print(f"\n{'='*50}")
        print("PERFORMANCE METRICS:")
        print(f"{'='*50}")
        print(f"Accuracy:  {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall:    {metrics['recall']:.4f}")
        print(f"F1-Score:  {metrics['f1_score']:.4f}")
        print(f"{'='*50}")

        # Save model
        model_path = os.path.join(self.models_dir, 'disease_prediction_model.pkl')
        with open(model_path, 'wb') as f:
            pickle.dump(best_model, f)
        print(f"\n✓ Model saved: {model_path}")

        return metrics

    def train_medication_demand_model(self, df: pd.DataFrame) -> dict:
        """Train Medication Demand Model (Random Forest Regressor)"""
        print("\n" + "=" * 70)
        print("TRAINING MODEL 3: MEDICATION DEMAND REGRESSOR")
        print("=" * 70)

        # Prepare features
        feature_cols = ['year', 'month', 'avg_age', 'serious_count',
                       'demand_lag1', 'demand_lag2']

        # Encode drug names
        le = LabelEncoder()
        df['drug_encoded'] = le.fit_transform(df['drug_name'].astype(str))
        self.label_encoders['demand_drug'] = le
        feature_cols.append('drug_encoded')

        X = df[feature_cols]
        y = df['demand_count']

        print(f"\nFeatures: {len(feature_cols)}")
        print(f"Samples: {len(X)}")
        print(f"Target mean: {y.mean():.2f}, std: {y.std():.2f}")

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        self.scalers['demand'] = scaler

        # Hyperparameter tuning
        print("\nPerforming hyperparameter tuning...")
        param_grid = {
            'n_estimators': [100, 200],
            'max_depth': [20, 30, None],
            'min_samples_split': [2, 5],
            'min_samples_leaf': [1, 2],
            'max_features': ['sqrt']
        }

        rf_base = RandomForestRegressor(random_state=42, n_jobs=-1)
        grid_search = GridSearchCV(
            rf_base, param_grid, cv=3, scoring='r2',
            n_jobs=-1, verbose=1
        )
        grid_search.fit(X_train_scaled, y_train)

        # Best model
        best_model = grid_search.best_estimator_
        print(f"\nBest parameters: {grid_search.best_params_}")

        # Cross-validation
        cv_scores = cross_val_score(best_model, X_train_scaled, y_train, cv=3, scoring='r2')
        print(f"Cross-validation R²: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

        # Predictions
        y_pred = best_model.predict(X_test_scaled)

        # Metrics
        metrics = {
            'model_name': 'Medication Demand Regressor',
            'r2_score': r2_score(y_test, y_pred),
            'mae': mean_absolute_error(y_test, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
            'mse': mean_squared_error(y_test, y_pred),
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'best_params': grid_search.best_params_,
            'feature_importance': dict(zip(feature_cols, best_model.feature_importances_))
        }

        print(f"\n{'='*50}")
        print("PERFORMANCE METRICS:")
        print(f"{'='*50}")
        print(f"R² Score:  {metrics['r2_score']:.4f}")
        print(f"MAE:       {metrics['mae']:.2f}")
        print(f"RMSE:      {metrics['rmse']:.2f}")
        print(f"{'='*50}")

        # Save model
        model_path = os.path.join(self.models_dir, 'medication_demand_model.pkl')
        with open(model_path, 'wb') as f:
            pickle.dump(best_model, f)
        print(f"\n✓ Model saved: {model_path}")

        return metrics

    def save_encoders_and_scalers(self):
        """Save label encoders and scalers"""
        encoders_path = os.path.join(self.models_dir, 'label_encoders.pkl')
        with open(encoders_path, 'wb') as f:
            pickle.dump(self.label_encoders, f)

        scalers_path = os.path.join(self.models_dir, 'scalers.pkl')
        with open(scalers_path, 'wb') as f:
            pickle.dump(self.scalers, f)

        print(f"\n✓ Label encoders saved: {encoders_path}")
        print(f"✓ Scalers saved: {scalers_path}")

    def generate_report(self, all_metrics: list):
        """Generate comprehensive training report"""
        print("\n" + "=" * 70)
        print("GENERATING TRAINING REPORT")
        print("=" * 70)

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        report_path = os.path.join(self.reports_dir, f'training_report_{timestamp}.txt')

        with open(report_path, 'w') as f:
            f.write("="*70 + "\n")
            f.write("MEDICAL ML MODELS - TRAINING REPORT\n")
            f.write("="*70 + "\n\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

            for metrics in all_metrics:
                f.write("\n" + "="*70 + "\n")
                f.write(f"{metrics['model_name'].upper()}\n")
                f.write("="*70 + "\n\n")

                if 'accuracy' in metrics:
                    # Classification metrics
                    f.write("PERFORMANCE METRICS:\n")
                    f.write(f"  Accuracy:  {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)\n")
                    f.write(f"  Precision: {metrics['precision']:.4f}\n")
                    f.write(f"  Recall:    {metrics['recall']:.4f}\n")
                    f.write(f"  F1-Score:  {metrics['f1_score']:.4f}\n")
                    f.write(f"  CV Mean:   {metrics['cv_mean']:.4f}\n")
                    f.write(f"  CV Std:    {metrics['cv_std']:.4f}\n\n")
                else:
                    # Regression metrics
                    f.write("PERFORMANCE METRICS:\n")
                    f.write(f"  R² Score:  {metrics['r2_score']:.4f}\n")
                    f.write(f"  MAE:       {metrics['mae']:.2f}\n")
                    f.write(f"  RMSE:      {metrics['rmse']:.2f}\n")
                    f.write(f"  CV Mean:   {metrics['cv_mean']:.4f}\n")
                    f.write(f"  CV Std:    {metrics['cv_std']:.4f}\n\n")

                f.write("HYPERPARAMETERS:\n")
                for param, value in metrics['best_params'].items():
                    f.write(f"  {param}: {value}\n")

                f.write("\nTOP 5 FEATURE IMPORTANCES:\n")
                sorted_features = sorted(metrics['feature_importance'].items(),
                                        key=lambda x: x[1], reverse=True)[:5]
                for feature, importance in sorted_features:
                    f.write(f"  {feature}: {importance:.4f}\n")

                if 'classification_report' in metrics:
                    f.write("\nCLASSIFICATION REPORT:\n")
                    f.write(metrics['classification_report'])
                    f.write("\n")

        print(f"✓ Report saved: {report_path}")

        # Print summary
        print("\n" + "=" * 70)
        print("TRAINING SUMMARY")
        print("=" * 70)

        for metrics in all_metrics:
            print(f"\n{metrics['model_name']}:")
            if 'accuracy' in metrics:
                status = "✓ PASS" if metrics['accuracy'] >= 0.80 else "✗ BELOW TARGET"
                print(f"  Accuracy: {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%) {status}")
            else:
                status = "✓ PASS" if metrics['r2_score'] >= 0.80 else "✗ BELOW TARGET"
                print(f"  R² Score: {metrics['r2_score']:.4f} {status}")

def main():
    """Main execution function"""
    trainer = MedicalModelTrainer()

    print("\n" + "=" * 70)
    print("MEDICAL ML MODELS - TRAINING PIPELINE")
    print("Target: >80% accuracy for all models")
    print("=" * 70)

    # Load training data
    interaction_df, disease_df, demand_df = trainer.load_training_data()

    # Train all models
    all_metrics = []

    # Model 1: Drug Interaction Classifier
    metrics_1 = trainer.train_drug_interaction_model(interaction_df)
    all_metrics.append(metrics_1)

    # Model 2: Disease Prediction Classifier
    metrics_2 = trainer.train_disease_prediction_model(disease_df)
    all_metrics.append(metrics_2)

    # Model 3: Medication Demand Regressor
    metrics_3 = trainer.train_medication_demand_model(demand_df)
    all_metrics.append(metrics_3)

    # Save encoders and scalers
    trainer.save_encoders_and_scalers()

    # Generate report
    trainer.generate_report(all_metrics)

    print("\n" + "=" * 70)
    print("✓ ALL MODELS TRAINED SUCCESSFULLY")
    print("=" * 70)
    print(f"\nModels saved in: {trainer.models_dir}/")
    print(f"Reports saved in: {trainer.reports_dir}/")
    print("\nProduction-ready files:")
    print("  - drug_interaction_model.pkl")
    print("  - disease_prediction_model.pkl")
    print("  - medication_demand_model.pkl")
    print("  - label_encoders.pkl")
    print("  - scalers.pkl")

if __name__ == "__main__":
    main()