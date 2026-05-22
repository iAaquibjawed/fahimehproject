"""
Medication Demand Prediction Model
Predicts future medication demand based on historical patterns and patient demographics
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import logging
from typing import List, Dict, Tuple, Optional
from datetime import datetime, timedelta
import json

logger = logging.getLogger(__name__)

class MedicationDemandModel:
    def __init__(self):
        self.model = RandomForestRegressor(n_estimators=100, random_state=42)
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_columns = []
        self.is_trained = False

    def prepare_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Prepare features for demand prediction"""
        features = pd.DataFrame()

        # Time-based features
        if 'date' in df.columns:
            df['date'] = pd.to_datetime(df['date'])
            features['day_of_week'] = df['date'].dt.dayofweek
            features['month'] = df['date'].dt.month
            features['quarter'] = df['date'].dt.quarter
            features['is_weekend'] = (df['date'].dt.dayofweek >= 5).astype(int)

        # Medication features
        if 'medication_id' in df.columns:
            features['medication_id'] = df['medication_id']

        if 'drug_class' in df.columns:
            if 'drug_class' not in self.label_encoders:
                self.label_encoders['drug_class'] = LabelEncoder()
                features['drug_class'] = self.label_encoders['drug_class'].fit_transform(df['drug_class'].astype(str))
            else:
                features['drug_class'] = self.label_encoders['drug_class'].transform(df['drug_class'].astype(str))

        # Patient demographics
        if 'patient_age_group' in df.columns:
            features['patient_age_group'] = df['patient_age_group']

        if 'patient_gender' in df.columns:
            if 'patient_gender' not in self.label_encoders:
                self.label_encoders['patient_gender'] = LabelEncoder()
                features['patient_gender'] = self.label_encoders['patient_gender'].fit_transform(df['patient_gender'].astype(str))
            else:
                features['patient_gender'] = self.label_encoders['patient_gender'].transform(df['patient_gender'].astype(str))

        # Seasonal patterns
        if 'season' in df.columns:
            if 'season' not in self.label_encoders:
                self.label_encoders['season'] = LabelEncoder()
                features['season'] = self.label_encoders['season'].fit_transform(df['season'].astype(str))
            else:
                features['season'] = self.label_encoders['season'].transform(df['season'].astype(str))

        # Historical demand features
        if 'previous_demand' in df.columns:
            features['previous_demand'] = df['previous_demand']

        if 'demand_trend' in df.columns:
            features['demand_trend'] = df['demand_trend']

        # External factors
        if 'weather_factor' in df.columns:
            features['weather_factor'] = df['weather_factor']

        if 'epidemic_factor' in df.columns:
            features['epidemic_factor'] = df['epidemic_factor']

        return features

    def train(self, data: pd.DataFrame):
        """Train the medication demand prediction model"""
        try:
            logger.info("Training medication demand prediction model...")

            # Prepare features
            X = self.prepare_features(data)
            y = data['demand_quantity']

            # Handle missing values
            X = X.fillna(0)
            y = y.fillna(0)

            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )

            # Scale features
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_test_scaled = self.scaler.transform(X_test)

            # Train model
            self.model.fit(X_train_scaled, y_train)

            # Evaluate model
            y_pred = self.model.predict(X_test_scaled)
            mae = mean_absolute_error(y_test, y_pred)
            mse = mean_squared_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)

            logger.info(f"Medication demand model trained:")
            logger.info(f"  MAE: {mae:.2f}")
            logger.info(f"  MSE: {mse:.2f}")
            logger.info(f"  R²: {r2:.3f}")

            self.feature_columns = X.columns.tolist()
            self.is_trained = True

            return {'mae': mae, 'mse': mse, 'r2': r2}

        except Exception as e:
            logger.error(f"Error training medication demand model: {str(e)}")
            raise

    def predict_demand(self, medication_id: str, drug_class: str,
                      days_ahead: int = 7, patient_age_group: str = "Adult",
                      patient_gender: str = "Both", season: str = "Spring",
                      previous_demand: float = 0, demand_trend: float = 0,
                      weather_factor: float = 1.0, epidemic_factor: float = 1.0) -> Dict[str, any]:
        """Predict medication demand for specified parameters"""
        try:
            if not self.is_trained:
                logger.warning("Model not trained, using rule-based prediction")
                return self._rule_based_prediction(medication_id, drug_class, days_ahead)

            # Prepare input data
            input_data = pd.DataFrame({
                'medication_id': [medication_id],
                'drug_class': [drug_class],
                'patient_age_group': [patient_age_group],
                'patient_gender': [patient_gender],
                'season': [season],
                'previous_demand': [previous_demand],
                'demand_trend': [demand_trend],
                'weather_factor': [weather_factor],
                'epidemic_factor': [epidemic_factor]
            })

            # Add date features
            future_date = datetime.now() + timedelta(days=days_ahead)
            input_data['date'] = [future_date]

            # Prepare features
            features = self.prepare_features(input_data)

            # Ensure all required features are present
            for col in self.feature_columns:
                if col not in features.columns:
                    features[col] = 0

            features = features[self.feature_columns]

            # Scale features
            features_scaled = self.scaler.transform(features)

            # Make prediction
            prediction = self.model.predict(features_scaled)[0]

            # Get feature importance
            importance = dict(zip(self.feature_columns, self.model.feature_importances_))

            # Calculate confidence interval (simplified)
            confidence_interval = self._calculate_confidence_interval(prediction, features_scaled)

            return {
                'medication_id': medication_id,
                'drug_class': drug_class,
                'predicted_demand': max(0, round(prediction)),
                'days_ahead': days_ahead,
                'confidence_interval': confidence_interval,
                'feature_importance': importance,
                'recommendations': self._get_demand_recommendations(prediction, drug_class)
            }

        except Exception as e:
            logger.error(f"Error predicting medication demand: {str(e)}")
            return self._rule_based_prediction(medication_id, drug_class, days_ahead)

    def _rule_based_prediction(self, medication_id: str, drug_class: str, days_ahead: int) -> Dict[str, any]:
        """Rule-based fallback for demand prediction"""

        # Base demand patterns by drug class
        base_demands = {
            'NSAID': 15,
            'Antidiabetic': 20,
            'ACE Inhibitor': 18,
            'Statin': 12,
            'PPI': 10,
            'Antibiotic': 25,
            'Analgesic': 30
        }

        base_demand = base_demands.get(drug_class, 10)

        # Adjust for time period
        daily_demand = base_demand / 7  # Convert weekly to daily
        predicted_demand = daily_demand * days_ahead

        # Add some randomness for realism
        variation = np.random.normal(0, predicted_demand * 0.1)
        predicted_demand = max(0, predicted_demand + variation)

        return {
            'medication_id': medication_id,
            'drug_class': drug_class,
            'predicted_demand': round(predicted_demand),
            'days_ahead': days_ahead,
            'confidence_interval': [round(predicted_demand * 0.8), round(predicted_demand * 1.2)],
            'feature_importance': {'drug_class': 0.8, 'days_ahead': 0.2},
            'recommendations': self._get_demand_recommendations(predicted_demand, drug_class)
        }

    def _calculate_confidence_interval(self, prediction: float, features: np.ndarray) -> List[int]:
        """Calculate confidence interval for prediction"""
        # Simplified confidence interval calculation
        std_error = prediction * 0.15  # 15% standard error
        lower_bound = max(0, prediction - 1.96 * std_error)
        upper_bound = prediction + 1.96 * std_error

        return [round(lower_bound), round(upper_bound)]

    def _get_demand_recommendations(self, predicted_demand: float, drug_class: str) -> Dict[str, str]:
        """Get recommendations based on predicted demand"""
        recommendations = {
            'inventory_action': 'Maintain current stock',
            'ordering_suggestion': 'Regular reorder',
            'priority_level': 'Normal'
        }

        if predicted_demand > 50:
            recommendations['inventory_action'] = 'Increase stock levels'
            recommendations['ordering_suggestion'] = 'Bulk order recommended'
            recommendations['priority_level'] = 'High'
        elif predicted_demand < 5:
            recommendations['inventory_action'] = 'Reduce stock levels'
            recommendations['ordering_suggestion'] = 'Small order sufficient'
            recommendations['priority_level'] = 'Low'

        # Special considerations by drug class
        if drug_class in ['Antibiotic', 'Emergency']:
            recommendations['priority_level'] = 'Critical'
            recommendations['inventory_action'] = 'Ensure adequate emergency stock'

        return recommendations

    def predict_bulk_demand(self, medications: List[Dict[str, any]], days_ahead: int = 7) -> List[Dict[str, any]]:
        """Predict demand for multiple medications"""
        predictions = []

        for med in medications:
            prediction = self.predict_demand(
                medication_id=med.get('medication_id', ''),
                drug_class=med.get('drug_class', ''),
                days_ahead=days_ahead,
                patient_age_group=med.get('patient_age_group', 'Adult'),
                patient_gender=med.get('patient_gender', 'Both'),
                season=med.get('season', 'Spring'),
                previous_demand=med.get('previous_demand', 0),
                demand_trend=med.get('demand_trend', 0),
                weather_factor=med.get('weather_factor', 1.0),
                epidemic_factor=med.get('epidemic_factor', 1.0)
            )
            predictions.append(prediction)

        return predictions

    def save_model(self, filepath: str):
        """Save the trained model"""
        try:
            model_data = {
                'model': self.model,
                'scaler': self.scaler,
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
            self.scaler = model_data['scaler']
            self.label_encoders = model_data['label_encoders']
            self.feature_columns = model_data['feature_columns']
            self.is_trained = True
            logger.info(f"Model loaded from {filepath}")
            logger.info(f"Model MAE: {model_data.get('mae', 'N/A')}")
            logger.info(f"Model R²: {model_data.get('r2', 'N/A')}")
            logger.info(f"Best parameters: {model_data.get('best_params', 'N/A')}")
        except Exception as e:
            logger.error(f"Error loading model: {str(e)}")
            raise
