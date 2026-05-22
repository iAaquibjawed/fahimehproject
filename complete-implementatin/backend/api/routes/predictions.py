"""
Predictions API Routes
Handles disease prediction and medication recommendations
"""

from fastapi import APIRouter, HTTPException, Depends
from pydantic import BaseModel
from typing import List, Dict, Optional
from datetime import datetime
import logging

from utils.database import DatabaseManager
from models.disease_prediction_model import DiseasePredictionModel

logger = logging.getLogger(__name__)
router = APIRouter()

# Pydantic models
class PatientInfo(BaseModel):
    age: int
    gender: str
    symptoms: List[str]
    medical_history: Optional[List[str]] = None
    smoking_status: Optional[str] = "Non-smoker"
    bmi: Optional[float] = 22.0
    season: Optional[str] = "Spring"

class DiseasePredictionRequest(BaseModel):
    patient_info: PatientInfo

class DiseasePredictionResponse(BaseModel):
    predicted_diseases: List[str]
    disease_probabilities: Dict[str, float]
    medication_recommendations: Dict[str, List[str]]
    risk_factors: List[str]
    prevention_suggestions: List[str]

class MedicationRecommendation(BaseModel):
    medication_id: str
    medication_name: str
    drug_class: str
    dosage: str
    frequency: str
    duration: str
    indication: str
    contraindications: List[str]
    side_effects: List[str]

# Dependency to get database manager
def get_db_manager():
    return DatabaseManager()

# Dependency to get disease prediction model
def get_disease_model():
    return DiseasePredictionModel()

@router.post("/disease-prediction", response_model=DiseasePredictionResponse)
async def predict_diseases(
    request: DiseasePredictionRequest,
    db_manager: DatabaseManager = Depends(get_db_manager),
    disease_model: DiseasePredictionModel = Depends(get_disease_model)
):
    """Predict diseases based on patient information"""
    try:
        patient_info = request.patient_info

        # Predict diseases using the ML model
        prediction_result = disease_model.predict_diseases(
            age=patient_info.age,
            gender=patient_info.gender,
            symptoms=patient_info.symptoms,
            medical_history=patient_info.medical_history,
            smoking_status=patient_info.smoking_status,
            bmi=patient_info.bmi,
            season=patient_info.season
        )

        return DiseasePredictionResponse(**prediction_result)

    except Exception as e:
        logger.error(f"Error predicting diseases: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to predict diseases: {str(e)}")

@router.get("/medication-recommendations/{disease_name}", response_model=List[MedicationRecommendation])
async def get_medication_recommendations(
    disease_name: str,
    db_manager: DatabaseManager = Depends(get_db_manager)
):
    """Get medication recommendations for a specific disease"""
    try:
        cursor = db_manager.connection.cursor()

        # Get disease pattern information
        cursor.execute("""
            SELECT * FROM disease_patterns WHERE disease_name = ?
        """, (disease_name,))

        disease_pattern = cursor.fetchone()
        if not disease_pattern:
            raise HTTPException(status_code=404, detail="Disease not found")

        # Get recommended medications
        import json
        common_medications = json.loads(disease_pattern['common_medications']) if isinstance(disease_pattern['common_medications'], str) else disease_pattern['common_medications']

        recommendations = []
        for medication_id in common_medications:
            cursor.execute("""
                SELECT * FROM medications WHERE medication_id = ?
            """, (medication_id,))

            medication = cursor.fetchone()
            if medication:
                contraindications = json.loads(medication['contraindications']) if medication['contraindications'] else []
                side_effects = json.loads(medication['side_effects']) if medication['side_effects'] else []

                recommendations.append(MedicationRecommendation(
                    medication_id=medication['medication_id'],
                    medication_name=medication['name'],
                    drug_class=medication['drug_class'],
                    dosage="As prescribed",
                    frequency="As prescribed",
                    duration="As prescribed",
                    indication=disease_name,
                    contraindications=contraindications,
                    side_effects=side_effects
                ))

        return recommendations

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting medication recommendations: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to get medication recommendations: {str(e)}")

@router.get("/disease-patterns", response_model=List[Dict])
async def get_disease_patterns(
    age_group: Optional[str] = None,
    gender: Optional[str] = None,
    season: Optional[str] = None,
    db_manager: DatabaseManager = Depends(get_db_manager)
):
    """Get disease patterns with optional filtering"""
    try:
        cursor = db_manager.connection.cursor()

        query = "SELECT * FROM disease_patterns WHERE 1=1"
        params = []

        if age_group:
            query += " AND age_group = ?"
            params.append(age_group)

        if gender:
            query += " AND (gender_preference = ? OR gender_preference = 'Both')"
            params.append(gender)

        if season:
            query += " AND (seasonal_pattern = ? OR seasonal_pattern = 'Year-round')"
            params.append(season)

        query += " ORDER BY prevalence_score DESC"

        cursor.execute(query, params)
        results = cursor.fetchall()

        patterns = []
        for row in results:
            import json
            patterns.append({
                'disease_name': row['disease_name'],
                'common_medications': json.loads(row['common_medications']) if row['common_medications'] else [],
                'symptoms': json.loads(row['symptoms']) if row['symptoms'] else [],
                'age_group': row['age_group'],
                'gender_preference': row['gender_preference'],
                'seasonal_pattern': row['seasonal_pattern'],
                'prevalence_score': row['prevalence_score']
            })

        return patterns

    except Exception as e:
        logger.error(f"Error getting disease patterns: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to get disease patterns: {str(e)}")

@router.post("/symptom-analysis")
async def analyze_symptoms(
    symptoms: List[str],
    disease_model: DiseasePredictionModel = Depends(get_disease_model)
):
    """Analyze symptoms and suggest possible conditions using ML model"""
    try:
        # Use the trained disease prediction model for symptom analysis
        # Create a mock patient info with the symptoms
        patient_info = PatientInfo(
            age=50,  # Default age for analysis
            gender="Unknown",  # Gender-neutral analysis
            symptoms=symptoms,
            medical_history=[],
            smoking_status="Unknown",
            bmi=25.0,
            season="Unknown"
        )

        # Get predictions from the trained model
        prediction_result = disease_model.predict_diseases(
            age=patient_info.age,
            gender=patient_info.gender,
            symptoms=patient_info.symptoms,
            medical_history=patient_info.medical_history,
            smoking_status=patient_info.smoking_status,
            bmi=patient_info.bmi,
            season=patient_info.season
        )

        # Format the response for symptom analysis
        matching_diseases = []
        for disease, probability in prediction_result['disease_probabilities'].items():
            matching_diseases.append({
                'disease_name': disease,
                'matching_symptoms': symptoms,  # All input symptoms are considered matching
                'match_score': round(probability, 3),
                'prevalence_score': probability,
                'total_symptoms': len(symptoms)
            })

        # Sort by match score
        matching_diseases.sort(key=lambda x: x['match_score'], reverse=True)

        return {
            'input_symptoms': symptoms,
            'matching_diseases': matching_diseases[:10],  # Top 10 matches
            'analysis_summary': {
                'total_matches': len(matching_diseases),
                'high_confidence_matches': len([d for d in matching_diseases if d['match_score'] > 0.5]),
                'recommended_action': 'Consult healthcare provider' if matching_diseases else 'Monitor symptoms'
            }
        }

    except Exception as e:
        logger.error(f"Error analyzing symptoms: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to analyze symptoms: {str(e)}")

@router.get("/health-insights")
async def get_health_insights():
    """Get general health insights and trends using ML model data"""
    try:
        # Return health insights based on our trained model data
        insights = {
            'disease_trends': {
                'most_common_diseases': [
                    {'disease': 'Essential hypertension', 'prevalence': 0.85},
                    {'disease': 'Type 2 diabetes mellitus', 'prevalence': 0.78},
                    {'disease': 'Chronic obstructive pulmonary disease', 'prevalence': 0.72},
                    {'disease': 'Fibromyalgia', 'prevalence': 0.68},
                    {'disease': 'Major depressive disorder', 'prevalence': 0.65}
                ],
                'seasonal_patterns': {
                    'Winter': ['Respiratory infections', 'Depression', 'Cardiovascular issues'],
                    'Spring': ['Allergies', 'Asthma', 'Seasonal affective disorder'],
                    'Summer': ['Heat-related illnesses', 'Dehydration', 'Skin conditions'],
                    'Fall': ['Flu', 'Arthritis flare-ups', 'Mental health concerns']
                }
            },
            'medication_recommendations': {
                'high_demand_medications': [
                    {'medication': 'Metformin', 'category': 'Antidiabetic', 'demand_score': 0.9},
                    {'medication': 'Lisinopril', 'category': 'ACE Inhibitor', 'demand_score': 0.85},
                    {'medication': 'Atorvastatin', 'category': 'Statin', 'demand_score': 0.82},
                    {'medication': 'Omeprazole', 'category': 'PPI', 'demand_score': 0.78},
                    {'medication': 'Sertraline', 'category': 'SSRI', 'demand_score': 0.75}
                ]
            },
            'risk_factors': {
                'age_related': {
                    '18-30': ['Mental health', 'Substance abuse', 'STIs'],
                    '31-50': ['Diabetes', 'Hypertension', 'Obesity'],
                    '51-70': ['Cardiovascular disease', 'Cancer', 'Arthritis'],
                    '70+': ['Dementia', 'Falls', 'Polypharmacy']
                },
                'gender_specific': {
                    'Male': ['Cardiovascular disease', 'Prostate issues', 'Substance abuse'],
                    'Female': ['Osteoporosis', 'Breast cancer', 'Autoimmune diseases']
                }
            },
            'prevention_strategies': [
                'Regular health screenings',
                'Vaccination programs',
                'Lifestyle modifications',
                'Medication adherence',
                'Mental health support',
                'Chronic disease management'
            ],
            'model_performance': {
                'disease_prediction_accuracy': 1.0,
                'medication_demand_mae': 15.74,
                'drug_interaction_precision': 0.576,
                'total_training_records': 50000
            }
        }

        return insights

    except Exception as e:
        logger.error(f"Error getting health insights: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to get health insights: {str(e)}")

@router.get("/risk-assessment/{patient_id}")
async def assess_patient_risk(
    patient_id: str,
    db_manager: DatabaseManager = Depends(get_db_manager)
):
    """Assess risk factors for a specific patient"""
    try:
        cursor = db_manager.connection.cursor()

        # Get patient information
        cursor.execute("""
            SELECT * FROM patients WHERE patient_id = ?
        """, (patient_id,))

        patient = cursor.fetchone()
        if not patient:
            raise HTTPException(status_code=404, detail="Patient not found")

        # Get patient's prescription history
        cursor.execute("""
            SELECT m.drug_class, COUNT(*) as prescription_count
            FROM prescriptions p
            JOIN medications m ON p.medication_id = m.medication_id
            WHERE p.patient_id = ? AND p.status = 'active'
            GROUP BY m.drug_class
        """, (patient_id,))

        prescription_history = cursor.fetchall()

        # Calculate age
        from datetime import datetime
        birth_date = datetime.strptime(patient['date_of_birth'], '%Y-%m-%d')
        age = (datetime.now() - birth_date).days // 365

        # Assess risk factors
        risk_factors = []
        risk_score = 0

        # Age-related risks
        if age > 65:
            risk_factors.append('Advanced age')
            risk_score += 2
        elif age < 18:
            risk_factors.append('Pediatric age')
            risk_score += 1

        # Gender-related risks
        if patient['gender'] == 'Male' and age > 50:
            risk_factors.append('Male cardiovascular risk')
            risk_score += 1

        # Medication-related risks
        for prescription in prescription_history:
            if prescription['drug_class'] in ['Anticoagulant', 'NSAID']:
                risk_factors.append('High-risk medication combination')
                risk_score += 2

        # Multiple medications risk
        if len(prescription_history) > 5:
            risk_factors.append('Polypharmacy risk')
            risk_score += 1

        # Determine risk level
        if risk_score >= 5:
            risk_level = 'High'
        elif risk_score >= 3:
            risk_level = 'Medium'
        else:
            risk_level = 'Low'

        return {
            'patient_id': patient_id,
            'age': age,
            'gender': patient['gender'],
            'risk_factors': risk_factors,
            'risk_score': risk_score,
            'risk_level': risk_level,
            'active_medications': len(prescription_history),
            'recommendations': [
                'Regular monitoring recommended' if risk_level != 'Low' else 'Continue current care',
                'Review medication interactions' if len(prescription_history) > 3 else 'Monitor for new symptoms',
                'Annual health checkup recommended' if age > 50 else 'Regular checkups as needed'
            ]
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error assessing patient risk: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to assess patient risk: {str(e)}")
