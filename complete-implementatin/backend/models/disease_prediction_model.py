"""
Disease Pattern Recognition Model
Predicts common diseases and associated medication needs based on patient demographics and symptoms
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, MultiLabelBinarizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from sklearn.multioutput import MultiOutputClassifier
import joblib
import logging
from typing import List, Dict, Tuple, Optional
import json

logger = logging.getLogger(__name__)

class DiseasePredictionModel:
    def __init__(self):
        self.model = MultiOutputClassifier(RandomForestClassifier(n_estimators=100, random_state=42))
        self.label_encoders = {}
        self.symptom_binarizer = MultiLabelBinarizer()
        self.feature_columns = []
        self.is_trained = False

    def prepare_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Prepare features for disease prediction"""
        features = pd.DataFrame()

        # Patient demographics
        if 'age' in df.columns:
            features['age'] = df['age']
            # Create age groups
            features['age_group'] = pd.cut(df['age'], bins=[0, 18, 35, 50, 65, 100],
                                          labels=['Child', 'Young Adult', 'Adult', 'Middle Age', 'Senior'])

        if 'gender' in df.columns:
            if 'gender' not in self.label_encoders:
                self.label_encoders['gender'] = LabelEncoder()
                features['gender'] = self.label_encoders['gender'].fit_transform(df['gender'].astype(str))
            else:
                features['gender'] = self.label_encoders['gender'].transform(df['gender'].astype(str))

        # Symptoms processing
        if 'symptoms' in df.columns:
            # Convert symptoms string to list
            symptoms_list = df['symptoms'].apply(lambda x: json.loads(x) if isinstance(x, str) else x)
            symptoms_encoded = self.symptom_binarizer.fit_transform(symptoms_list)

            # Add symptom features
            for i, symptom in enumerate(self.symptom_binarizer.classes_):
                features[f'symptom_{symptom}'] = symptoms_encoded[:, i]

        # Medical history
        if 'medical_history' in df.columns:
            history_list = df['medical_history'].apply(lambda x: json.loads(x) if isinstance(x, str) else x)
            history_encoded = self.symptom_binarizer.fit_transform(history_list)

            for i, condition in enumerate(self.symptom_binarizer.classes_):
                features[f'history_{condition}'] = history_encoded[:, i]

        # Lifestyle factors
        if 'smoking_status' in df.columns:
            if 'smoking_status' not in self.label_encoders:
                self.label_encoders['smoking_status'] = LabelEncoder()
                features['smoking_status'] = self.label_encoders['smoking_status'].fit_transform(df['smoking_status'].astype(str))
            else:
                features['smoking_status'] = self.label_encoders['smoking_status'].transform(df['smoking_status'].astype(str))

        if 'bmi' in df.columns:
            features['bmi'] = df['bmi']
            # Create BMI categories
            features['bmi_category'] = pd.cut(df['bmi'], bins=[0, 18.5, 25, 30, 100],
                                             labels=['Underweight', 'Normal', 'Overweight', 'Obese'])

        # Seasonal factors
        if 'season' in df.columns:
            if 'season' not in self.label_encoders:
                self.label_encoders['season'] = LabelEncoder()
                features['season'] = self.label_encoders['season'].fit_transform(df['season'].astype(str))
            else:
                features['season'] = self.label_encoders['season'].transform(df['season'].astype(str))

        return features

    def train(self, data: pd.DataFrame):
        """Train the disease prediction model"""
        try:
            logger.info("Training disease prediction model...")

            # Prepare features
            X = self.prepare_features(data)

            # Prepare target variables (diseases)
            diseases_list = data['diseases'].apply(lambda x: json.loads(x) if isinstance(x, str) else x)
            y = self.symptom_binarizer.fit_transform(diseases_list)

            # Handle missing values
            X = X.fillna(0)

            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )

            # Train model
            self.model.fit(X_train, y_train)

            # Evaluate model
            y_pred = self.model.predict(X_test)

            # Calculate accuracy for each disease
            disease_accuracies = {}
            for i, disease in enumerate(self.symptom_binarizer.classes_):
                accuracy = accuracy_score(y_test[:, i], y_pred[:, i])
                disease_accuracies[disease] = accuracy

            logger.info(f"Disease prediction model trained")
            logger.info(f"Average accuracy: {np.mean(list(disease_accuracies.values())):.3f}")

            self.feature_columns = X.columns.tolist()
            self.is_trained = True

            return disease_accuracies

        except Exception as e:
            logger.error(f"Error training disease prediction model: {str(e)}")
            raise

    def predict_diseases(self, age: int, gender: str, symptoms: List[str],
                        medical_history: List[str] = None, smoking_status: str = "Non-smoker",
                        bmi: float = 22.0, season: str = "Spring") -> Dict[str, any]:
        """Predict likely diseases based on patient information"""
        try:
            if not self.is_trained:
                logger.warning("Model not trained, using rule-based prediction")
                return self._rule_based_prediction(age, gender, symptoms, medical_history)

            # Prepare input data
            input_data = pd.DataFrame({
                'age': [age],
                'gender': [gender],
                'symptoms': [json.dumps(symptoms)],
                'medical_history': [json.dumps(medical_history or [])],
                'smoking_status': [smoking_status],
                'bmi': [bmi],
                'season': [season]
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
            probabilities = self.model.predict_proba(features)[0]

            # Get predicted diseases
            predicted_diseases = []
            disease_probabilities = {}

            for i, disease in enumerate(self.symptom_binarizer.classes_):
                if prediction[i] == 1:
                    predicted_diseases.append(disease)
                    disease_probabilities[disease] = float(probabilities[i][1])

            # Get medication recommendations
            medication_recommendations = self._get_medication_recommendations(predicted_diseases)

            return {
                'predicted_diseases': predicted_diseases,
                'disease_probabilities': disease_probabilities,
                'medication_recommendations': medication_recommendations,
                'risk_factors': self._identify_risk_factors(age, gender, symptoms, medical_history),
                'prevention_suggestions': self._get_prevention_suggestions(predicted_diseases)
            }

        except Exception as e:
            logger.error(f"Error predicting diseases: {str(e)}")
            return self._rule_based_prediction(age, gender, symptoms, medical_history)

    def _rule_based_prediction(self, age: int, gender: str, symptoms: List[str],
                              medical_history: List[str] = None) -> Dict[str, any]:
        """Rule-based fallback for disease prediction"""

        predicted_diseases = []
        disease_probabilities = {}

        # Symptom-based disease mapping
        symptom_disease_map = {
            'High blood pressure': ['Hypertension'],
            'Chest pain': ['Heart Disease', 'Angina'],
            'Shortness of breath': ['Asthma', 'Heart Disease', 'COPD'],
            'Cough': ['Common Cold', 'Bronchitis', 'Pneumonia'],
            'Fever': ['Infection', 'Common Cold', 'Flu'],
            'Headache': ['Migraine', 'Tension Headache'],
            'Joint pain': ['Arthritis', 'Rheumatoid Arthritis'],
            'Fatigue': ['Diabetes', 'Anemia', 'Depression'],
            'Increased thirst': ['Diabetes'],
            'Frequent urination': ['Diabetes', 'UTI'],
            'Stomach pain': ['Gastritis', 'Peptic Ulcer'],
            'Nausea': ['Gastritis', 'Food Poisoning'],
            'Dizziness': ['Low Blood Pressure', 'Anemia'],
            'Weight loss': ['Diabetes', 'Hyperthyroidism'],
            'Weight gain': ['Hypothyroidism', 'Diabetes']
        }

        # Age and gender-based patterns
        age_gender_patterns = {
            ('Senior', 'Male'): ['Heart Disease', 'Prostate Issues'],
            ('Senior', 'Female'): ['Osteoporosis', 'Heart Disease'],
            ('Adult', 'Male'): ['Heart Disease', 'High Blood Pressure'],
            ('Adult', 'Female'): ['Migraine', 'Anemia'],
            ('Young Adult', 'Both'): ['Anxiety', 'Depression'],
            ('Child', 'Both'): ['Common Cold', 'Asthma']
        }

        # Determine age group
        if age < 18:
            age_group = 'Child'
        elif age < 35:
            age_group = 'Young Adult'
        elif age < 65:
            age_group = 'Adult'
        else:
            age_group = 'Senior'

        # Predict based on symptoms
        for symptom in symptoms:
            if symptom in symptom_disease_map:
                for disease in symptom_disease_map[symptom]:
                    if disease not in predicted_diseases:
                        predicted_diseases.append(disease)
                        disease_probabilities[disease] = 0.7

        # Add age/gender patterns
        key = (age_group, gender)
        if key in age_gender_patterns:
            for disease in age_gender_patterns[key]:
                if disease not in predicted_diseases:
                    predicted_diseases.append(disease)
                    disease_probabilities[disease] = 0.6

        # Get medication recommendations
        medication_recommendations = self._get_medication_recommendations(predicted_diseases)

        return {
            'predicted_diseases': predicted_diseases,
            'disease_probabilities': disease_probabilities,
            'medication_recommendations': medication_recommendations,
            'risk_factors': self._identify_risk_factors(age, gender, symptoms, medical_history),
            'prevention_suggestions': self._get_prevention_suggestions(predicted_diseases)
        }

    def _get_medication_recommendations(self, diseases: List[str]) -> Dict[str, List[str]]:
        """Get medication recommendations for predicted diseases"""

        disease_medications = {
            'Hypertension': ['Lisinopril', 'Amlodipine', 'Hydrochlorothiazide'],
            'Diabetes': ['Metformin', 'Insulin', 'Glipizide'],
            'Heart Disease': ['Aspirin', 'Atorvastatin', 'Metoprolol'],
            'High Cholesterol': ['Atorvastatin', 'Simvastatin', 'Rosuvastatin'],
            'Asthma': ['Albuterol', 'Fluticasone', 'Montelukast'],
            'COPD': ['Albuterol', 'Tiotropium', 'Prednisone'],
            'Common Cold': ['Acetaminophen', 'Ibuprofen', 'Decongestant'],
            'Flu': ['Oseltamivir', 'Acetaminophen', 'Ibuprofen'],
            'Migraine': ['Sumatriptan', 'Ibuprofen', 'Acetaminophen'],
            'Arthritis': ['Ibuprofen', 'Naproxen', 'Methotrexate'],
            'Gastritis': ['Omeprazole', 'Ranitidine', 'Antacids'],
            'Peptic Ulcer': ['Omeprazole', 'Amoxicillin', 'Clarithromycin'],
            'Anemia': ['Iron Supplements', 'Folic Acid', 'Vitamin B12'],
            'Depression': ['Sertraline', 'Fluoxetine', 'Citalopram'],
            'Anxiety': ['Lorazepam', 'Alprazolam', 'Sertraline']
        }

        recommendations = {}
        for disease in diseases:
            if disease in disease_medications:
                recommendations[disease] = disease_medications[disease]

        return recommendations

    def _identify_risk_factors(self, age: int, gender: str, symptoms: List[str],
                              medical_history: List[str] = None) -> List[str]:
        """Identify risk factors based on patient information"""
        risk_factors = []

        # Age-related risks
        if age > 65:
            risk_factors.append('Advanced age')
        elif age < 18:
            risk_factors.append('Pediatric age group')

        # Gender-specific risks
        if gender == 'Male' and age > 50:
            risk_factors.append('Male cardiovascular risk')
        elif gender == 'Female' and age > 50:
            risk_factors.append('Female osteoporosis risk')

        # Symptom-based risks
        if 'Chest pain' in symptoms:
            risk_factors.append('Cardiovascular symptoms')
        if 'Shortness of breath' in symptoms:
            risk_factors.append('Respiratory symptoms')
        if 'Fever' in symptoms:
            risk_factors.append('Infectious symptoms')

        # Medical history risks
        if medical_history:
            if 'Diabetes' in medical_history:
                risk_factors.append('Diabetes history')
            if 'Heart Disease' in medical_history:
                risk_factors.append('Cardiovascular history')
            if 'High Blood Pressure' in medical_history:
                risk_factors.append('Hypertension history')

        return risk_factors

    def _get_prevention_suggestions(self, diseases: List[str]) -> List[str]:
        """Get prevention suggestions for predicted diseases"""
        suggestions = []

        disease_preventions = {
            'Hypertension': ['Regular exercise', 'Low sodium diet', 'Weight management'],
            'Diabetes': ['Healthy diet', 'Regular exercise', 'Blood sugar monitoring'],
            'Heart Disease': ['Heart-healthy diet', 'Regular exercise', 'Smoking cessation'],
            'High Cholesterol': ['Low-fat diet', 'Regular exercise', 'Weight management'],
            'Asthma': ['Avoid triggers', 'Regular medication', 'Monitor air quality'],
            'COPD': ['Smoking cessation', 'Avoid pollutants', 'Regular exercise'],
            'Common Cold': ['Hand hygiene', 'Avoid close contact', 'Boost immunity'],
            'Flu': ['Annual vaccination', 'Hand hygiene', 'Avoid crowds'],
            'Migraine': ['Identify triggers', 'Regular sleep', 'Stress management'],
            'Arthritis': ['Regular exercise', 'Weight management', 'Joint protection'],
            'Gastritis': ['Avoid spicy foods', 'Limit alcohol', 'Stress management'],
            'Peptic Ulcer': ['Avoid NSAIDs', 'Limit alcohol', 'Stress management'],
            'Anemia': ['Iron-rich diet', 'Vitamin C intake', 'Regular checkups'],
            'Depression': ['Regular exercise', 'Social support', 'Professional help'],
            'Anxiety': ['Stress management', 'Regular exercise', 'Professional help']
        }

        for disease in diseases:
            if disease in disease_preventions:
                suggestions.extend(disease_preventions[disease])

        return list(set(suggestions))  # Remove duplicates

    def save_model(self, filepath: str):
        """Save the trained model"""
        try:
            model_data = {
                'model': self.model,
                'label_encoders': self.label_encoders,
                'symptom_binarizer': self.symptom_binarizer,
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
            self.symptom_binarizer = model_data['symptom_binarizer']
            self.feature_columns = model_data['feature_columns']
            self.is_trained = True  # Ensure this is set to True
            logger.info(f"Model loaded from {filepath}")
            logger.info(f"Model accuracy: {model_data.get('accuracy', 'N/A')}")
            logger.info(f"Best parameters: {model_data.get('best_params', 'N/A')}")
            logger.info(f"Model is_trained status: {self.is_trained}")
        except Exception as e:
            logger.error(f"Error loading model: {str(e)}")
            raise
