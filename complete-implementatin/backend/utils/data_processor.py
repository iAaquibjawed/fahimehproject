"""
Data Processor Utility
Handles data processing, cleaning, and preparation for ML models
"""

import pandas as pd
import numpy as np
import logging
from typing import List, Dict, Optional, Tuple
from datetime import datetime, timedelta
import json
import requests
import os

logger = logging.getLogger(__name__)

class DataProcessor:
    def __init__(self):
        self.data_cache = {}

    def load_sample_data(self) -> Dict[str, pd.DataFrame]:
        """Load sample data for training models"""
        try:
            # Generate synthetic prescription data
            prescription_data = self._generate_synthetic_prescriptions()

            # Generate synthetic interaction data
            interaction_data = self._generate_synthetic_interactions()

            # Generate synthetic demand data
            demand_data = self._generate_synthetic_demand()

            # Generate synthetic disease data
            disease_data = self._generate_synthetic_disease_patterns()

            return {
                'prescriptions': prescription_data,
                'interactions': interaction_data,
                'demand': demand_data,
                'diseases': disease_data
            }

        except Exception as e:
            logger.error(f"Error loading sample data: {str(e)}")
            raise

    def _generate_synthetic_prescriptions(self) -> pd.DataFrame:
        """Generate synthetic prescription data for training"""

        medications = [
            ('MED001', 'Aspirin', 'NSAID', 'Tablet', '100mg'),
            ('MED002', 'Metformin', 'Antidiabetic', 'Tablet', '500mg'),
            ('MED003', 'Lisinopril', 'ACE Inhibitor', 'Tablet', '10mg'),
            ('MED004', 'Atorvastatin', 'Statin', 'Tablet', '20mg'),
            ('MED005', 'Omeprazole', 'PPI', 'Capsule', '20mg'),
            ('MED006', 'Albuterol', 'Bronchodilator', 'Inhaler', '90mcg'),
            ('MED007', 'Warfarin', 'Anticoagulant', 'Tablet', '5mg'),
            ('MED008', 'Insulin', 'Antidiabetic', 'Injection', '100 units/ml'),
            ('MED009', 'Prednisone', 'Corticosteroid', 'Tablet', '5mg'),
            ('MED010', 'Amoxicillin', 'Antibiotic', 'Capsule', '500mg')
        ]

        patients = [
            ('PAT001', 'John', 'Doe', '1980-05-15', 'Male'),
            ('PAT002', 'Jane', 'Smith', '1975-08-22', 'Female'),
            ('PAT003', 'Bob', 'Johnson', '1990-12-03', 'Male'),
            ('PAT004', 'Alice', 'Brown', '1985-03-10', 'Female'),
            ('PAT005', 'Charlie', 'Wilson', '1970-11-25', 'Male')
        ]

        prescriptions = []

        # Generate prescriptions for the last 6 months
        start_date = datetime.now() - timedelta(days=180)

        for i in range(1000):  # Generate 1000 prescriptions
            med_id, med_name, drug_class, dosage_form, strength = np.random.choice(len(medications))
            patient_id, first_name, last_name, dob, gender = np.random.choice(len(patients))

            # Generate prescription date
            days_offset = np.random.randint(0, 180)
            prescription_date = start_date + timedelta(days=days_offset)

            # Generate dosage and frequency
            dosages = ['1 tablet', '2 tablets', '1 capsule', '1 inhaler', '1 injection']
            frequencies = ['Once daily', 'Twice daily', 'Three times daily', 'As needed']
            durations = ['7 days', '14 days', '30 days', '90 days']

            prescriptions.append({
                'prescription_id': f'RX{datetime.now().strftime("%Y%m%d")}{i:04d}',
                'patient_id': patients[patient_id][0],
                'medication_id': medications[med_id][0],
                'medication_name': medications[med_id][1],
                'drug_class': medications[med_id][2],
                'dosage_form': medications[med_id][3],
                'strength': medications[med_id][4],
                'dosage': np.random.choice(dosages),
                'frequency': np.random.choice(frequencies),
                'duration': np.random.choice(durations),
                'quantity': np.random.randint(10, 100),
                'prescribed_by': f'Dr. {np.random.choice(["Smith", "Johnson", "Brown", "Wilson"])}',
                'prescription_date': prescription_date.strftime('%Y-%m-%d'),
                'patient_age': 2024 - int(patients[patient_id][3][:4]),
                'patient_gender': patients[patient_id][4]
            })

        return pd.DataFrame(prescriptions)

    def _generate_synthetic_interactions(self) -> pd.DataFrame:
        """Generate synthetic drug interaction data"""

        interactions = [
            ('MED001', 'MED007', 'NSAID', 'Anticoagulant', 'Pharmacodynamic', 'Severe', 'Increased bleeding risk'),
            ('MED002', 'MED008', 'Antidiabetic', 'Antidiabetic', 'Pharmacodynamic', 'Moderate', 'Enhanced hypoglycemic effect'),
            ('MED003', 'MED005', 'ACE Inhibitor', 'PPI', 'Pharmacodynamic', 'Mild', 'Potential interaction'),
            ('MED004', 'MED009', 'Statin', 'Corticosteroid', 'Pharmacokinetic', 'Moderate', 'Increased statin levels'),
            ('MED006', 'MED009', 'Bronchodilator', 'Corticosteroid', 'Pharmacodynamic', 'Mild', 'Enhanced bronchodilation'),
            ('MED001', 'MED003', 'NSAID', 'ACE Inhibitor', 'Pharmacodynamic', 'Moderate', 'Reduced ACE inhibitor effectiveness'),
            ('MED007', 'MED010', 'Anticoagulant', 'Antibiotic', 'Pharmacokinetic', 'Severe', 'Altered anticoagulant metabolism'),
            ('MED002', 'MED004', 'Antidiabetic', 'Statin', 'Pharmacodynamic', 'Mild', 'Potential interaction'),
            ('MED005', 'MED008', 'PPI', 'Antidiabetic', 'Pharmacokinetic', 'Mild', 'Potential absorption changes'),
            ('MED001', 'MED004', 'NSAID', 'Statin', 'Pharmacodynamic', 'Mild', 'Potential interaction')
        ]

        interaction_data = []

        for med1, med2, class1, class2, interaction_type, severity, description in interactions:
            interaction_data.append({
                'medication_1': med1,
                'medication_2': med2,
                'drug_class_1': class1,
                'drug_class_2': class2,
                'dosage_form_1': 'Tablet',
                'dosage_form_2': 'Tablet',
                'strength_1': 1.0,
                'strength_2': 1.0,
                'frequency_1': 1,
                'frequency_2': 1,
                'interaction_type': interaction_type,
                'interaction_severity': severity,
                'description': description,
                'clinical_effects': f'Clinical effects of {description.lower()}',
                'management': f'Management strategy for {severity.lower()} interaction'
            })

        return pd.DataFrame(interaction_data)

    def _generate_synthetic_demand(self) -> pd.DataFrame:
        """Generate synthetic medication demand data"""

        medications = [
            ('MED001', 'Aspirin', 'NSAID'),
            ('MED002', 'Metformin', 'Antidiabetic'),
            ('MED003', 'Lisinopril', 'ACE Inhibitor'),
            ('MED004', 'Atorvastatin', 'Statin'),
            ('MED005', 'Omeprazole', 'PPI'),
            ('MED006', 'Albuterol', 'Bronchodilator'),
            ('MED007', 'Warfarin', 'Anticoagulant'),
            ('MED008', 'Insulin', 'Antidiabetic'),
            ('MED009', 'Prednisone', 'Corticosteroid'),
            ('MED010', 'Amoxicillin', 'Antibiotic')
        ]

        demand_data = []

        # Generate demand data for the last 12 months
        start_date = datetime.now() - timedelta(days=365)

        for i in range(365):  # Daily data for a year
            current_date = start_date + timedelta(days=i)

            for med_id, med_name, drug_class in medications:
                # Base demand varies by medication type
                base_demands = {
                    'NSAID': 15,
                    'Antidiabetic': 20,
                    'ACE Inhibitor': 18,
                    'Statin': 12,
                    'PPI': 10,
                    'Bronchodilator': 8,
                    'Anticoagulant': 5,
                    'Corticosteroid': 6,
                    'Antibiotic': 25
                }

                base_demand = base_demands.get(drug_class, 10)

                # Add seasonal variation
                month = current_date.month
                seasonal_factor = 1.0

                if drug_class == 'Bronchodilator' and month in [11, 12, 1, 2]:  # Winter
                    seasonal_factor = 1.5
                elif drug_class == 'Antibiotic' and month in [12, 1, 2, 3]:  # Cold season
                    seasonal_factor = 1.3
                elif drug_class == 'NSAID' and month in [6, 7, 8]:  # Summer activities
                    seasonal_factor = 1.2

                # Add day of week variation
                day_factor = 1.0
                if current_date.weekday() in [5, 6]:  # Weekend
                    day_factor = 0.8

                # Add random variation
                random_factor = np.random.normal(1.0, 0.2)

                # Calculate final demand
                demand = max(0, int(base_demand * seasonal_factor * day_factor * random_factor))

                demand_data.append({
                    'date': current_date.strftime('%Y-%m-%d'),
                    'medication_id': med_id,
                    'medication_name': med_name,
                    'drug_class': drug_class,
                    'demand_quantity': demand,
                    'patient_age_group': np.random.choice(['Child', 'Young Adult', 'Adult', 'Senior']),
                    'patient_gender': np.random.choice(['Male', 'Female']),
                    'season': self._get_season(current_date.month),
                    'previous_demand': max(0, demand + np.random.randint(-5, 5)),
                    'demand_trend': np.random.uniform(0.8, 1.2),
                    'weather_factor': np.random.uniform(0.9, 1.1),
                    'epidemic_factor': np.random.uniform(0.95, 1.05)
                })

        return pd.DataFrame(demand_data)

    def _generate_synthetic_disease_patterns(self) -> pd.DataFrame:
        """Generate synthetic disease pattern data"""

        diseases = [
            ('Hypertension', ['MED003', 'MED001'], ['High blood pressure', 'Headaches', 'Dizziness'], 'Adult', 'Both', 'Year-round', 0.85),
            ('Diabetes Type 2', ['MED002', 'MED008'], ['Increased thirst', 'Frequent urination', 'Fatigue'], 'Adult', 'Both', 'Year-round', 0.75),
            ('High Cholesterol', ['MED004'], ['Chest pain', 'Fatigue'], 'Adult', 'Both', 'Year-round', 0.70),
            ('Gastric Ulcer', ['MED005'], ['Stomach pain', 'Nausea', 'Heartburn'], 'Adult', 'Both', 'Year-round', 0.60),
            ('Asthma', ['MED006', 'MED009'], ['Shortness of breath', 'Wheezing', 'Cough'], 'Both', 'Both', 'Year-round', 0.65),
            ('Heart Disease', ['MED003', 'MED001', 'MED007'], ['Chest pain', 'Shortness of breath', 'Fatigue'], 'Senior', 'Both', 'Year-round', 0.55),
            ('Common Cold', ['MED001', 'MED010'], ['Runny nose', 'Cough', 'Sore throat'], 'Both', 'Both', 'Winter', 0.80),
            ('Flu', ['MED010', 'MED001'], ['Fever', 'Body aches', 'Fatigue'], 'Both', 'Both', 'Winter', 0.70),
            ('Migraine', ['MED001'], ['Severe headache', 'Nausea', 'Sensitivity to light'], 'Adult', 'Female', 'Year-round', 0.45),
            ('Arthritis', ['MED001', 'MED009'], ['Joint pain', 'Stiffness', 'Swelling'], 'Senior', 'Both', 'Year-round', 0.50)
        ]

        disease_data = []

        for disease_name, common_medications, symptoms, age_group, gender_preference, seasonal_pattern, prevalence_score in diseases:
            disease_data.append({
                'disease_name': disease_name,
                'common_medications': json.dumps(common_medications),
                'symptoms': json.dumps(symptoms),
                'age_group': age_group,
                'gender_preference': gender_preference,
                'seasonal_pattern': seasonal_pattern,
                'prevalence_score': prevalence_score
            })

        return pd.DataFrame(disease_data)

    def _get_season(self, month: int) -> str:
        """Get season based on month"""
        if month in [12, 1, 2]:
            return 'Winter'
        elif month in [3, 4, 5]:
            return 'Spring'
        elif month in [6, 7, 8]:
            return 'Summer'
        else:
            return 'Fall'

    def prepare_interaction_training_data(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """Prepare data for drug interaction model training"""
        try:
            # Create features
            features = df[['drug_class_1', 'drug_class_2', 'dosage_form_1', 'dosage_form_2',
                          'strength_1', 'strength_2', 'frequency_1', 'frequency_2']].copy()

            # Create target variable
            target = df['interaction_severity']

            return features, target

        except Exception as e:
            logger.error(f"Error preparing interaction training data: {str(e)}")
            raise

    def prepare_demand_training_data(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """Prepare data for medication demand model training"""
        try:
            # Create features
            features = df[['medication_id', 'drug_class', 'patient_age_group', 'patient_gender',
                          'season', 'previous_demand', 'demand_trend', 'weather_factor', 'epidemic_factor']].copy()

            # Add date features
            df['date'] = pd.to_datetime(df['date'])
            features['day_of_week'] = df['date'].dt.dayofweek
            features['month'] = df['date'].dt.month
            features['quarter'] = df['date'].dt.quarter

            # Create target variable
            target = df['demand_quantity']

            return features, target

        except Exception as e:
            logger.error(f"Error preparing demand training data: {str(e)}")
            raise

    def prepare_disease_training_data(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """Prepare data for disease prediction model training"""
        try:
            # Create features
            features = df[['age', 'gender', 'symptoms', 'medical_history', 'smoking_status', 'bmi', 'season']].copy()

            # Create target variable (diseases)
            target = df['diseases']

            return features, target

        except Exception as e:
            logger.error(f"Error preparing disease training data: {str(e)}")
            raise

    def download_external_data(self, source: str) -> Optional[pd.DataFrame]:
        """Download external data from various sources"""
        try:
            if source == 'kaggle':
                # Placeholder for Kaggle data download
                logger.info("Kaggle data download not implemented yet")
                return None
            elif source == 'nhs':
                # Placeholder for NHS data download
                logger.info("NHS data download not implemented yet")
                return None
            else:
                logger.warning(f"Unknown data source: {source}")
                return None

        except Exception as e:
            logger.error(f"Error downloading external data: {str(e)}")
            return None

    def validate_data_quality(self, df: pd.DataFrame) -> Dict[str, any]:
        """Validate data quality and return statistics"""
        try:
            quality_report = {
                'total_rows': len(df),
                'total_columns': len(df.columns),
                'missing_values': df.isnull().sum().to_dict(),
                'duplicate_rows': df.duplicated().sum(),
                'data_types': df.dtypes.to_dict(),
                'memory_usage': df.memory_usage(deep=True).sum(),
                'quality_score': 0.0
            }

            # Calculate quality score
            missing_percentage = (df.isnull().sum().sum() / (len(df) * len(df.columns))) * 100
            duplicate_percentage = (df.duplicated().sum() / len(df)) * 100

            quality_score = max(0, 100 - missing_percentage - duplicate_percentage)
            quality_report['quality_score'] = round(quality_score, 2)

            return quality_report

        except Exception as e:
            logger.error(f"Error validating data quality: {str(e)}")
            return {'error': str(e)}
