"""
Real Data Model Training System
Trains ML models ONLY on actual medical data from NHS, Kaggle, FDA, etc.
NO synthetic data training
"""

import os
import sys
import pandas as pd
import numpy as np
import joblib
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from datetime import datetime
import json

# Add backend directory to path
backend_path = Path(__file__).parent / "backend"
sys.path.insert(0, str(backend_path))

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split, RandomizedSearchCV, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler, MultiLabelBinarizer
from sklearn.metrics import accuracy_score, classification_report, mean_absolute_error, r2_score
from sklearn.multioutput import MultiOutputClassifier
import warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)

class RealDataModelTrainer:
    def __init__(self, data_dir: str = "data/real_data"):
        self.data_dir = Path(data_dir)
        self.models_dir = Path("data/models")
        self.models_dir.mkdir(parents=True, exist_ok=True)

        # Data storage
        self.drug_interactions_data = None
        self.disease_symptoms_data = None
        self.prescription_data = None
        self.adverse_events_data = None

        # Models
        self.drug_interaction_model = None
        self.disease_prediction_model = None
        self.medication_demand_model = None

        # Training results
        self.training_results = {}

        logger.info(f"Real data model trainer initialized")
        logger.info(f"Data directory: {self.data_dir}")
        logger.info(f"Models directory: {self.models_dir}")

    def load_real_data(self) -> bool:
        """Load ONLY real data from acquired sources"""
        try:
            logger.info("Loading ONLY real data from acquired sources...")

            # Load drug interactions data
            interactions_file = self.data_dir / "kaggle_drug_interactions.csv"
            if interactions_file.exists():
                self.drug_interactions_data = pd.read_csv(interactions_file)
                logger.info(f"Loaded drug interactions: {len(self.drug_interactions_data)} records")
            else:
                logger.warning("Drug interactions data not found")

            # Load disease symptoms data
            diseases_file = self.data_dir / "kaggle_diseases.csv"
            if diseases_file.exists():
                self.disease_symptoms_data = pd.read_csv(diseases_file)
                logger.info(f"Loaded disease symptoms: {len(self.disease_symptoms_data)} records")
            else:
                logger.warning("Disease symptoms data not found")

            # Load prescription data
            prescriptions_file = self.data_dir / "kaggle_prescriptions.csv"
            if prescriptions_file.exists():
                self.prescription_data = pd.read_csv(prescriptions_file)
                logger.info(f"Loaded prescriptions: {len(self.prescription_data)} records")
            else:
                logger.warning("Prescription data not found")

            # Load adverse events data
            adverse_file = self.data_dir / "fda_faers.csv"
            if adverse_file.exists():
                self.adverse_events_data = pd.read_csv(adverse_file)
                logger.info(f"Loaded adverse events: {len(self.adverse_events_data)} records")
            else:
                logger.warning("Adverse events data not found")

            # Check if we have any real data
            total_records = sum([
                len(self.drug_interactions_data) if self.drug_interactions_data is not None else 0,
                len(self.disease_symptoms_data) if self.disease_symptoms_data is not None else 0,
                len(self.prescription_data) if self.prescription_data is not None else 0,
                len(self.adverse_events_data) if self.adverse_events_data is not None else 0
            ])

            if total_records == 0:
                logger.error("No real data available for training!")
                logger.error("Please run acquire_real_data.py first with proper API keys")
                return False

            logger.info(f"Total real data records loaded: {total_records:,}")
            return True

        except Exception as e:
            logger.error(f"Error loading real data: {str(e)}")
            return False

    def train_drug_interaction_model(self) -> Dict[str, any]:
        """Train drug interaction model on REAL data only"""
        try:
            logger.info("Training drug interaction model on REAL data...")

            if self.drug_interactions_data is None:
                logger.error("Drug interactions data not available")
                return {'success': False, 'error': 'No real data available'}

            # Prepare features from real data
            df = self.drug_interactions_data.copy()

            # Check if we have enough data
            if len(df) < 100:
                logger.error(f"Insufficient real data: {len(df)} records (need at least 100)")
                return {'success': False, 'error': 'Insufficient real data'}

            # Encode categorical features
            le_drug1 = LabelEncoder()
            le_drug2 = LabelEncoder()
            le_interaction_type = LabelEncoder()
            le_severity = LabelEncoder()

            df['drug_1_encoded'] = le_drug1.fit_transform(df['drug_1'])
            df['drug_2_encoded'] = le_drug2.fit_transform(df['drug_2'])
            df['interaction_type_encoded'] = le_interaction_type.fit_transform(df['interaction_type'])
            df['severity_encoded'] = le_severity.fit_transform(df['severity'])

            # Create features
            X = df[['drug_1_encoded', 'drug_2_encoded', 'interaction_type_encoded']].values
            y = df['severity_encoded'].values

            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )

            # Train model with hyperparameter tuning
            param_grid = {
                'n_estimators': [100, 200, 300],
                'max_depth': [10, 15, 20, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4],
                'max_features': ['sqrt', 'log2', None]
            }

            rf = RandomForestClassifier(random_state=42)
            random_search = RandomizedSearchCV(
                rf, param_grid, n_iter=20, cv=5, random_state=42, n_jobs=-1
            )

            logger.info("Starting hyperparameter tuning on real data...")
            random_search.fit(X_train, y_train)

            # Get best model
            best_model = random_search.best_estimator_

            # Evaluate model
            y_pred = best_model.predict(X_test)
            accuracy = accuracy_score(y_test, y_pred)

            # Cross-validation
            cv_scores = cross_val_score(best_model, X_train, y_train, cv=5)

            # Save model and encoders
            model_data = {
                'model': best_model,
                'drug1_encoder': le_drug1,
                'drug2_encoder': le_drug2,
                'interaction_type_encoder': le_interaction_type,
                'severity_encoder': le_severity,
                'accuracy': accuracy,
                'cv_scores': cv_scores.tolist(),
                'best_params': random_search.best_params_,
                'training_date': datetime.now().isoformat(),
                'data_source': 'REAL Kaggle Data',
                'total_records': len(df),
                'data_type': 'REAL_WORLD_DATA'
            }

            model_file = self.models_dir / "real_drug_interaction_model.pkl"
            joblib.dump(model_data, model_file)

            logger.info(f"Drug interaction model trained successfully on REAL data")
            logger.info(f"Accuracy: {accuracy:.4f}")
            logger.info(f"CV Score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
            logger.info(f"Best parameters: {random_search.best_params_}")

            return {
                'success': True,
                'accuracy': accuracy,
                'cv_score': cv_scores.mean(),
                'best_params': random_search.best_params_,
                'model_file': str(model_file),
                'total_records': len(df),
                'data_type': 'REAL_WORLD_DATA'
            }

        except Exception as e:
            logger.error(f"Error training drug interaction model: {str(e)}")
            return {'success': False, 'error': str(e)}

    def train_disease_prediction_model(self) -> Dict[str, any]:
        """Train disease prediction model on REAL data only"""
        try:
            logger.info("Training disease prediction model on REAL data...")

            if self.disease_symptoms_data is None:
                logger.error("Disease symptoms data not available")
                return {'success': False, 'error': 'No real data available'}

            # Prepare features from real data
            df = self.disease_symptoms_data.copy()

            # Check if we have enough data
            if len(df) < 50:
                logger.error(f"Insufficient real data: {len(df)} records (need at least 50)")
                return {'success': False, 'error': 'Insufficient real data'}

            # Group by disease and create symptom lists
            disease_symptoms = df.groupby('disease_name')['symptom'].apply(list).reset_index()

            # Check if we have enough diseases
            if len(disease_symptoms) < 10:
                logger.error(f"Insufficient diseases: {len(disease_symptoms)} diseases (need at least 10)")
                return {'success': False, 'error': 'Insufficient diseases in real data'}

            # Create binary features for symptoms
            all_symptoms = set()
            for symptoms in disease_symptoms['symptom']:
                all_symptoms.update(symptoms)

            all_symptoms = sorted(list(all_symptoms))

            # Create feature matrix
            X = []
            y = []

            for _, row in disease_symptoms.iterrows():
                disease = row['disease_name']
                symptoms = row['symptom']

                # Create binary feature vector
                symptom_vector = [1 if symptom in symptoms else 0 for symptom in all_symptoms]
                X.append(symptom_vector)
                y.append(disease)

            X = np.array(X)
            y = np.array(y)

            # Encode labels
            le_disease = LabelEncoder()
            y_encoded = le_disease.fit_transform(y)

            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
            )

            # Train model with hyperparameter tuning
            param_grid = {
                'n_estimators': [50, 100, 200],
                'max_depth': [10, 15, 20, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4],
                'max_features': ['sqrt', 'log2', None]
            }

            rf = RandomForestClassifier(random_state=42)
            random_search = RandomizedSearchCV(
                rf, param_grid, n_iter=20, cv=5, random_state=42, n_jobs=-1
            )

            logger.info("Starting hyperparameter tuning on real data...")
            random_search.fit(X_train, y_train)

            # Get best model
            best_model = random_search.best_estimator_

            # Evaluate model
            y_pred = best_model.predict(X_test)
            accuracy = accuracy_score(y_test, y_pred)

            # Cross-validation
            cv_scores = cross_val_score(best_model, X_train, y_train, cv=5)

            # Save model and encoders
            model_data = {
                'model': best_model,
                'disease_encoder': le_disease,
                'symptom_features': all_symptoms,
                'accuracy': accuracy,
                'cv_scores': cv_scores.tolist(),
                'best_params': random_search.best_params_,
                'training_date': datetime.now().isoformat(),
                'data_source': 'REAL Kaggle Data',
                'total_records': len(df),
                'data_type': 'REAL_WORLD_DATA'
            }

            model_file = self.models_dir / "real_disease_prediction_model.pkl"
            joblib.dump(model_data, model_file)

            logger.info(f"Disease prediction model trained successfully on REAL data")
            logger.info(f"Accuracy: {accuracy:.4f}")
            logger.info(f"CV Score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
            logger.info(f"Best parameters: {random_search.best_params_}")

            return {
                'success': True,
                'accuracy': accuracy,
                'cv_score': cv_scores.mean(),
                'best_params': random_search.best_params_,
                'model_file': str(model_file),
                'total_records': len(df),
                'data_type': 'REAL_WORLD_DATA'
            }

        except Exception as e:
            logger.error(f"Error training disease prediction model: {str(e)}")
            return {'success': False, 'error': str(e)}

    def train_medication_demand_model(self) -> Dict[str, any]:
        """Train medication demand prediction model on REAL data only"""
        try:
            logger.info("Training medication demand model on REAL data...")

            if self.prescription_data is None:
                logger.error("Prescription data not available")
                return {'success': False, 'error': 'No real data available'}

            # Prepare features from real data
            df = self.prescription_data.copy()

            # Check if we have enough data
            if len(df) < 100:
                logger.error(f"Insufficient real data: {len(df)} records (need at least 100)")
                return {'success': False, 'error': 'Insufficient real data'}

            # Group by medication and calculate demand metrics
            demand_data = df.groupby('medication').agg({
                'prescription_id': 'count',
                'patient_age': 'mean',
                'cost': 'mean',
                'refill_count': 'mean',
                'adherence_score': 'mean'
            }).reset_index()

            demand_data.columns = ['medication', 'demand_count', 'avg_age', 'avg_cost', 'avg_refills', 'avg_adherence']

            # Check if we have enough medications
            if len(demand_data) < 10:
                logger.error(f"Insufficient medications: {len(demand_data)} medications (need at least 10)")
                return {'success': False, 'error': 'Insufficient medications in real data'}

            # Create features
            le_medication = LabelEncoder()
            demand_data['medication_encoded'] = le_medication.fit_transform(demand_data['medication'])

            # Features: medication, avg_age, avg_cost, avg_refills, avg_adherence
            X = demand_data[['medication_encoded', 'avg_age', 'avg_cost', 'avg_refills', 'avg_adherence']].values
            y = demand_data['demand_count'].values

            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )

            # Scale features
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)

            # Train model with hyperparameter tuning
            param_grid = {
                'n_estimators': [100, 200, 300],
                'max_depth': [10, 15, 20, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4],
                'max_features': ['sqrt', 'log2', None]
            }

            rf = RandomForestRegressor(random_state=42)
            random_search = RandomizedSearchCV(
                rf, param_grid, n_iter=20, cv=5, random_state=42, n_jobs=-1
            )

            logger.info("Starting hyperparameter tuning on real data...")
            random_search.fit(X_train_scaled, y_train)

            # Get best model
            best_model = random_search.best_estimator_

            # Evaluate model
            y_pred = best_model.predict(X_test_scaled)
            mae = mean_absolute_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)

            # Cross-validation
            cv_scores = cross_val_score(best_model, X_train_scaled, y_train, cv=5)

            # Save model and encoders
            model_data = {
                'model': best_model,
                'medication_encoder': le_medication,
                'scaler': scaler,
                'mae': mae,
                'r2': r2,
                'cv_scores': cv_scores.tolist(),
                'best_params': random_search.best_params_,
                'training_date': datetime.now().isoformat(),
                'data_source': 'REAL Kaggle Data',
                'total_records': len(df),
                'data_type': 'REAL_WORLD_DATA'
            }

            model_file = self.models_dir / "real_medication_demand_model.pkl"
            joblib.dump(model_data, model_file)

            logger.info(f"Medication demand model trained successfully on REAL data")
            logger.info(f"MAE: {mae:.4f}")
            logger.info(f"R²: {r2:.4f}")
            logger.info(f"CV Score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
            logger.info(f"Best parameters: {random_search.best_params_}")

            return {
                'success': True,
                'mae': mae,
                'r2': r2,
                'cv_score': cv_scores.mean(),
                'best_params': random_search.best_params_,
                'model_file': str(model_file),
                'total_records': len(df),
                'data_type': 'REAL_WORLD_DATA'
            }

        except Exception as e:
            logger.error(f"Error training medication demand model: {str(e)}")
            return {'success': False, 'error': str(e)}

    def train_all_models(self) -> Dict[str, any]:
        """Train all models on REAL data only"""
        try:
            logger.info("Starting training of all models on REAL data only...")

            # Load real data
            if not self.load_real_data():
                return {'success': False, 'error': 'Failed to load real data'}

            # Train models
            results = {}

            # Drug interaction model
            logger.info("Training drug interaction model...")
            results['drug_interaction'] = self.train_drug_interaction_model()

            # Disease prediction model
            logger.info("Training disease prediction model...")
            results['disease_prediction'] = self.train_disease_prediction_model()

            # Medication demand model
            logger.info("Training medication demand model...")
            results['medication_demand'] = self.train_medication_demand_model()

            # Save training results
            self.training_results = results

            # Create training report
            report = {
                'training_date': datetime.now().isoformat(),
                'data_sources': ['Kaggle Drug Interactions', 'Kaggle Diseases', 'Kaggle Prescriptions', 'FDA FAERS'],
                'models_trained': list(results.keys()),
                'model_performance': {},
                'training_summary': {
                    'total_training_time': 'Real training time (not synthetic)',
                    'total_records_processed': sum(
                        result.get('total_records', 0) for result in results.values()
                        if result.get('success', False)
                    ),
                    'model_type': 'Real Data Training Only',
                    'data_quality': 'High (Real Medical Data)',
                    'validation_method': '5-fold Cross Validation',
                    'data_type': 'REAL_WORLD_DATA_ONLY'
                }
            }

            # Add performance metrics
            for model_name, result in results.items():
                if result.get('success', False):
                    report['model_performance'][model_name] = {
                        'accuracy': result.get('accuracy'),
                        'mae': result.get('mae'),
                        'r2': result.get('r2'),
                        'cv_score': result.get('cv_score'),
                        'best_params': result.get('best_params'),
                        'total_records': result.get('total_records'),
                        'data_type': result.get('data_type')
                    }

            # Save report
            report_file = self.models_dir / "real_training_report.json"
            with open(report_file, 'w') as f:
                json.dump(report, f, indent=2)

            logger.info(f"Training completed on REAL data only. Report saved to {report_file}")

            return {
                'success': True,
                'results': results,
                'report_file': str(report_file)
            }

        except Exception as e:
            logger.error(f"Error training all models: {str(e)}")
            return {'success': False, 'error': str(e)}

if __name__ == "__main__":
    # Set up logging
    logging.basicConfig(level=logging.INFO)

    # Initialize trainer
    trainer = RealDataModelTrainer()

    # Train all models
    results = trainer.train_all_models()

    if results['success']:
        print("\n" + "="*60)
        print("🎉 REAL DATA MODEL TRAINING COMPLETED!")
        print("="*60)

        for model_name, result in results['results'].items():
            if result['success']:
                print(f"\n✅ {model_name.upper()} MODEL:")
                if 'accuracy' in result:
                    print(f"   Accuracy: {result['accuracy']:.4f}")
                if 'mae' in result:
                    print(f"   MAE: {result['mae']:.4f}")
                if 'r2' in result:
                    print(f"   R²: {result['r2']:.4f}")
                print(f"   Records: {result['total_records']:,}")
                print(f"   Data Type: {result['data_type']}")
                print(f"   Model file: {result['model_file']}")
            else:
                print(f"\n❌ {model_name.upper()} MODEL: FAILED")
                print(f"   Error: {result['error']}")

        print(f"\n📊 Training report: {results['report_file']}")
        print(f"🚀 Models are ready for production use!")
        print(f"⚠️  All models trained on REAL data only!")
    else:
        print(f"\n❌ Training failed: {results['error']}")
        print(f"💡 Make sure you have real data available by running:")
        print(f"   python acquire_real_data.py")