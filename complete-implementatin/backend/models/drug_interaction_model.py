"""
Drug Interaction Detection Model
Uses machine learning to predict potential drug interactions
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import joblib
import logging
from typing import List, Dict, Tuple, Optional
import json

logger = logging.getLogger(__name__)

class DrugInteractionModel:
    def __init__(self):
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.label_encoders = {}
        self.feature_columns = []
        self.is_trained = False

    def prepare_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Prepare features for the interaction model"""
        # Create interaction features
        features = pd.DataFrame()

        # Drug class interactions
        features['drug_class_1'] = df['drug_class_1']
        features['drug_class_2'] = df['drug_class_2']

        # Encode categorical features
        categorical_features = ['drug_class_1', 'drug_class_2', 'dosage_form_1', 'dosage_form_2']

        for feature in categorical_features:
            if feature in df.columns:
                if feature not in self.label_encoders:
                    self.label_encoders[feature] = LabelEncoder()
                    features[feature] = self.label_encoders[feature].fit_transform(df[feature].astype(str))
                else:
                    features[feature] = self.label_encoders[feature].transform(df[feature].astype(str))

        # Add numerical features
        numerical_features = ['strength_1', 'strength_2', 'frequency_1', 'frequency_2']
        for feature in numerical_features:
            if feature in df.columns:
                features[feature] = pd.to_numeric(df[feature], errors='coerce').fillna(0)

        # Create interaction indicators
        features['same_drug_class'] = (features['drug_class_1'] == features['drug_class_2']).astype(int)
        features['different_dosage_forms'] = (features['dosage_form_1'] != features['dosage_form_2']).astype(int)

        return features

    def train(self, data: pd.DataFrame):
        """Train the drug interaction model"""
        try:
            logger.info("Training drug interaction model...")

            # Prepare features
            X = self.prepare_features(data)
            y = data['interaction_severity']

            # Encode target variable
            if 'severity' not in self.label_encoders:
                self.label_encoders['severity'] = LabelEncoder()
                y_encoded = self.label_encoders['severity'].fit_transform(y)
            else:
                y_encoded = self.label_encoders['severity'].transform(y)

            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
            )

            # Train model
            self.model.fit(X_train, y_train)

            # Evaluate model
            y_pred = self.model.predict(X_test)
            accuracy = accuracy_score(y_test, y_pred)

            logger.info(f"Drug interaction model trained with accuracy: {accuracy:.3f}")
            logger.info(f"Classification Report:\n{classification_report(y_test, y_pred)}")

            self.feature_columns = X.columns.tolist()
            self.is_trained = True

            return accuracy

        except Exception as e:
            logger.error(f"Error training drug interaction model: {str(e)}")
            raise

    def predict_interaction(self, medication_1: str, medication_2: str,
                          drug_class_1: str, drug_class_2: str,
                          dosage_form_1: str = "Tablet", dosage_form_2: str = "Tablet",
                          strength_1: float = 1.0, strength_2: float = 1.0,
                          frequency_1: int = 1, frequency_2: int = 1) -> Dict[str, any]:
        """Predict drug interaction between two medications"""
        try:
            if not self.is_trained:
                logger.warning("Model not trained, using rule-based prediction")
                return self._rule_based_prediction(medication_1, medication_2, drug_class_1, drug_class_2)

            # Prepare input data
            input_data = pd.DataFrame({
                'drug_class_1': [drug_class_1],
                'drug_class_2': [drug_class_2],
                'dosage_form_1': [dosage_form_1],
                'dosage_form_2': [dosage_form_2],
                'strength_1': [strength_1],
                'strength_2': [strength_2],
                'frequency_1': [frequency_1],
                'frequency_2': [frequency_2]
            })

            # Prepare features
            features = self.prepare_features(input_data)

            # Ensure all required features are present
            for col in self.feature_columns:
                if col not in features.columns:
                    features[col] = 0

            features = features[self.feature_columns]

            # Make prediction
            prediction = self.model.predict(features)[0]
            probability = self.model.predict_proba(features)[0]

            # Decode prediction
            severity = self.label_encoders['severity'].inverse_transform([prediction])[0]

            # Get interaction details
            interaction_details = self._get_interaction_details(medication_1, medication_2, severity)

            return {
                'medication_1': medication_1,
                'medication_2': medication_2,
                'interaction_severity': severity,
                'probability': float(max(probability)),
                'interaction_type': interaction_details['type'],
                'description': interaction_details['description'],
                'clinical_effects': interaction_details['clinical_effects'],
                'management': interaction_details['management'],
                'recommendation': interaction_details['recommendation']
            }

        except Exception as e:
            logger.error(f"Error predicting drug interaction: {str(e)}")
            return self._rule_based_prediction(medication_1, medication_2, drug_class_1, drug_class_2)

    def _rule_based_prediction(self, med1: str, med2: str, class1: str, class2: str) -> Dict[str, any]:
        """Rule-based fallback for drug interaction prediction"""

        # Known interaction patterns
        interaction_rules = {
            ('NSAID', 'ACE Inhibitor'): {
                'severity': 'Moderate',
                'type': 'Pharmacodynamic',
                'description': 'Increased risk of kidney damage',
                'clinical_effects': 'May reduce effectiveness of ACE inhibitor',
                'management': 'Monitor kidney function',
                'recommendation': 'Consider alternative pain management'
            },
            ('Anticoagulant', 'NSAID'): {
                'severity': 'Severe',
                'type': 'Pharmacodynamic',
                'description': 'Increased bleeding risk',
                'clinical_effects': 'May cause excessive bleeding',
                'management': 'Monitor for bleeding signs',
                'recommendation': 'Avoid combination or use with caution'
            },
            ('Statin', 'Antifungal'): {
                'severity': 'Severe',
                'type': 'Pharmacokinetic',
                'description': 'Increased statin levels',
                'clinical_effects': 'Risk of muscle damage',
                'management': 'Monitor for muscle pain',
                'recommendation': 'Reduce statin dose or use alternative'
            }
        }

        # Check for known interactions
        key = (class1, class2)
        reverse_key = (class2, class1)

        if key in interaction_rules:
            result = interaction_rules[key].copy()
        elif reverse_key in interaction_rules:
            result = interaction_rules[reverse_key].copy()
        else:
            result = {
                'severity': 'None',
                'type': 'Unknown',
                'description': 'No known interaction',
                'clinical_effects': 'None expected',
                'management': 'Monitor as usual',
                'recommendation': 'Safe to use together'
            }

        result.update({
            'medication_1': med1,
            'medication_2': med2,
            'interaction_severity': result['severity'],
            'interaction_type': result['type'],  # Map 'type' to 'interaction_type'
            'probability': 0.8 if result['severity'] != 'None' else 0.1
        })

        return result

    def _get_interaction_details(self, med1: str, med2: str, severity: str) -> Dict[str, str]:
        """Get detailed interaction information"""
        details = {
            'type': 'Pharmacodynamic',
            'description': f'Potential interaction between {med1} and {med2}',
            'clinical_effects': 'Monitor patient closely',
            'management': 'Consider alternative medications',
            'recommendation': 'Consult with healthcare provider'
        }

        if severity == 'Severe':
            details['recommendation'] = 'Avoid combination - high risk'
        elif severity == 'Moderate':
            details['recommendation'] = 'Use with caution and monitoring'
        elif severity == 'Mild':
            details['recommendation'] = 'Monitor for adverse effects'
        else:
            details['recommendation'] = 'Safe to use together'

        return details

    def save_model(self, filepath: str):
        """Save the trained model"""
        try:
            model_data = {
                'model': self.model,
                'label_encoders': self.label_encoders,
                'feature_columns': self.feature_columns,
                'is_trained': self.is_trained
            }
            joblib.dump(model_data, filepath)
            logger.info(f"Model saved to {filepath}")
        except Exception as e:
            logger.error(f"Error saving model: {str(e)}")
            raise

    def load_model(self, filepath: str):
        """Load a pre-trained model"""
        try:
            model_data = joblib.load(filepath)
            self.model = model_data['model']
            self.label_encoders = model_data['label_encoders']
            self.feature_columns = model_data['feature_columns']
            self.is_trained = True
            logger.info(f"Model loaded from {filepath}")
            logger.info(f"Model accuracy: {model_data.get('accuracy', 'N/A')}")
            logger.info(f"Best parameters: {model_data.get('best_params', 'N/A')}")
        except Exception as e:
            logger.error(f"Error loading model: {str(e)}")
            raise
