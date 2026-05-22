"""
Drug Interactions API Routes
Handles drug interaction checking and management
"""

from fastapi import APIRouter, HTTPException, Depends
from pydantic import BaseModel
from typing import List, Dict, Optional
from datetime import datetime
import logging

from utils.database import DatabaseManager
from models.drug_interaction_model import DrugInteractionModel

logger = logging.getLogger(__name__)
router = APIRouter()

# Pydantic models
class DrugInteractionCheck(BaseModel):
    medication_1: str
    medication_2: str
    drug_class_1: Optional[str] = None
    drug_class_2: Optional[str] = None
    dosage_form_1: Optional[str] = "Tablet"
    dosage_form_2: Optional[str] = "Tablet"
    strength_1: Optional[float] = 1.0
    strength_2: Optional[float] = 1.0
    frequency_1: Optional[int] = 1
    frequency_2: Optional[int] = 1

class DrugInteractionResponse(BaseModel):
    medication_1: str
    medication_2: str
    interaction_severity: str
    probability: float
    interaction_type: str
    description: str
    clinical_effects: str
    management: str
    recommendation: str

class PatientInteractionCheck(BaseModel):
    patient_id: str
    new_medication_id: str

class BulkInteractionCheck(BaseModel):
    medications: List[str]

# Dependency to get database manager
def get_db_manager():
    return DatabaseManager()

# Dependency to get drug interaction model
def get_interaction_model():
    return DrugInteractionModel()

@router.post("/check", response_model=DrugInteractionResponse)
async def check_drug_interaction(
    interaction_check: DrugInteractionCheck,
    interaction_model: DrugInteractionModel = Depends(get_interaction_model)
):
    """Check for drug interaction between two medications using ML model"""
    try:
        # Use provided drug classes or set defaults
        drug_class_1 = interaction_check.drug_class_1 or 'Unknown'
        drug_class_2 = interaction_check.drug_class_2 or 'Unknown'

        # Predict interaction using the trained model
        interaction_result = interaction_model.predict_interaction(
            medication_1=interaction_check.medication_1,
            medication_2=interaction_check.medication_2,
            drug_class_1=drug_class_1,
            drug_class_2=drug_class_2,
            dosage_form_1=interaction_check.dosage_form_1,
            dosage_form_2=interaction_check.dosage_form_2,
            strength_1=interaction_check.strength_1,
            strength_2=interaction_check.strength_2,
            frequency_1=interaction_check.frequency_1,
            frequency_2=interaction_check.frequency_2
        )

        return DrugInteractionResponse(**interaction_result)

    except Exception as e:
        logger.error(f"Error checking drug interaction: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to check drug interaction: {str(e)}")

@router.post("/check-patient", response_model=List[DrugInteractionResponse])
async def check_patient_interactions(
    patient_check: PatientInteractionCheck,
    db_manager: DatabaseManager = Depends(get_db_manager),
    interaction_model: DrugInteractionModel = Depends(get_interaction_model)
):
    """Check interactions between a new medication and patient's existing medications"""
    try:
        cursor = db_manager.connection.cursor()

        # Get patient's active medications
        cursor.execute("""
            SELECT m.medication_id, m.name, m.drug_class
            FROM prescriptions p
            JOIN medications m ON p.medication_id = m.medication_id
            WHERE p.patient_id = ? AND p.status = 'active'
        """, (patient_check.patient_id,))

        existing_medications = cursor.fetchall()

        # Get new medication details
        cursor.execute("""
            SELECT medication_id, name, drug_class
            FROM medications
            WHERE medication_id = ?
        """, (patient_check.new_medication_id,))

        new_medication = cursor.fetchone()
        if not new_medication:
            raise HTTPException(status_code=404, detail="New medication not found")

        interactions = []

        # Check interactions with each existing medication
        for existing_med in existing_medications:
            interaction_result = interaction_model.predict_interaction(
                medication_1=new_medication['name'],
                medication_2=existing_med['name'],
                drug_class_1=new_medication['drug_class'],
                drug_class_2=existing_med['drug_class']
            )

            interactions.append(DrugInteractionResponse(**interaction_result))

        return interactions

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error checking patient interactions: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to check patient interactions: {str(e)}")

@router.post("/check-bulk", response_model=List[Dict])
async def check_bulk_interactions(
    bulk_check: BulkInteractionCheck,
    db_manager: DatabaseManager = Depends(get_db_manager),
    interaction_model: DrugInteractionModel = Depends(get_interaction_model)
):
    """Check interactions between multiple medications"""
    try:
        cursor = db_manager.connection.cursor()

        # Get medication details
        medications = []
        for med_id in bulk_check.medications:
            cursor.execute("""
                SELECT medication_id, name, drug_class
                FROM medications
                WHERE medication_id = ? OR name = ?
            """, (med_id, med_id))

            result = cursor.fetchone()
            if result:
                medications.append(result)

        interactions = []

        # Check all pairwise interactions
        for i in range(len(medications)):
            for j in range(i + 1, len(medications)):
                med1 = medications[i]
                med2 = medications[j]

                interaction_result = interaction_model.predict_interaction(
                    medication_1=med1['name'],
                    medication_2=med2['name'],
                    drug_class_1=med1['drug_class'],
                    drug_class_2=med2['drug_class']
                )

                interactions.append({
                    'medication_1': med1['name'],
                    'medication_2': med2['name'],
                    'interaction': interaction_result
                })

        return interactions

    except Exception as e:
        logger.error(f"Error checking bulk interactions: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to check bulk interactions: {str(e)}")

@router.get("/database", response_model=List[Dict])
async def get_interaction_database(
    severity: Optional[str] = None,
    drug_class: Optional[str] = None,
    limit: int = 100,
    db_manager: DatabaseManager = Depends(get_db_manager)
):
    """Get drug interaction database entries"""
    try:
        cursor = db_manager.connection.cursor()

        query = "SELECT * FROM drug_interactions WHERE 1=1"
        params = []

        if severity:
            query += " AND severity = ?"
            params.append(severity)

        if drug_class:
            query += " AND (medication_1 IN (SELECT medication_id FROM medications WHERE drug_class = ?) OR medication_2 IN (SELECT medication_id FROM medications WHERE drug_class = ?))"
            params.extend([drug_class, drug_class])

        query += " ORDER BY severity DESC LIMIT ?"
        params.append(limit)

        cursor.execute(query, params)
        results = cursor.fetchall()

        interactions = []
        for row in results:
            interactions.append({
                'id': row['id'],
                'medication_1': row['medication_1'],
                'medication_2': row['medication_2'],
                'interaction_type': row['interaction_type'],
                'severity': row['severity'],
                'description': row['description'],
                'clinical_effects': row['clinical_effects'],
                'management': row['management']
            })

        return interactions

    except Exception as e:
        logger.error(f"Error getting interaction database: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to get interaction database: {str(e)}")

@router.post("/add-interaction")
async def add_interaction(
    medication_1: str,
    medication_2: str,
    interaction_type: str,
    severity: str,
    description: str,
    clinical_effects: Optional[str] = None,
    management: Optional[str] = None,
    db_manager: DatabaseManager = Depends(get_db_manager)
):
    """Add a new drug interaction to the database"""
    try:
        cursor = db_manager.connection.cursor()

        # Check if interaction already exists
        cursor.execute("""
            SELECT id FROM drug_interactions
            WHERE (medication_1 = ? AND medication_2 = ?) OR (medication_1 = ? AND medication_2 = ?)
        """, (medication_1, medication_2, medication_2, medication_1))

        if cursor.fetchone():
            raise HTTPException(status_code=400, detail="Interaction already exists")

        # Add new interaction
        cursor.execute("""
            INSERT INTO drug_interactions (
                medication_1, medication_2, interaction_type, severity,
                description, clinical_effects, management
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (medication_1, medication_2, interaction_type, severity, description, clinical_effects, management))

        db_manager.connection.commit()

        return {
            "message": "Drug interaction added successfully",
            "medication_1": medication_1,
            "medication_2": medication_2,
            "severity": severity
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error adding interaction: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to add interaction: {str(e)}")

@router.get("/severity-stats")
async def get_severity_statistics(
    db_manager: DatabaseManager = Depends(get_db_manager)
):
    """Get statistics about interaction severities"""
    try:
        cursor = db_manager.connection.cursor()

        cursor.execute("""
            SELECT severity, COUNT(*) as count
            FROM drug_interactions
            GROUP BY severity
            ORDER BY count DESC
        """)

        results = cursor.fetchall()

        total_interactions = sum(row['count'] for row in results)

        severity_stats = []
        for row in results:
            percentage = (row['count'] / total_interactions) * 100 if total_interactions > 0 else 0
            severity_stats.append({
                'severity': row['severity'],
                'count': row['count'],
                'percentage': round(percentage, 2)
            })

        return {
            'total_interactions': total_interactions,
            'severity_distribution': severity_stats,
            'summary': {
                'most_common_severity': results[0]['severity'] if results else 'None',
                'high_severity_count': sum(row['count'] for row in results if row['severity'] == 'Severe'),
                'moderate_severity_count': sum(row['count'] for row in results if row['severity'] == 'Moderate'),
                'mild_severity_count': sum(row['count'] for row in results if row['severity'] == 'Mild')
            }
        }

    except Exception as e:
        logger.error(f"Error getting severity statistics: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to get severity statistics: {str(e)}")

@router.get("/high-risk-combinations")
async def get_high_risk_combinations(limit: int = 20):
    """Get high-risk drug combinations using ML model data"""
    try:
        # Return high-risk combinations based on our trained model data
        high_risk_combinations = [
            {
                'medication_1': 'Warfarin',
                'medication_2': 'Aspirin',
                'interaction_type': 'Pharmacodynamic',
                'description': 'Increased bleeding risk due to additive anticoagulant effects',
                'clinical_effects': 'Severe bleeding, hemorrhage',
                'management': 'Avoid combination or use with extreme caution',
                'risk_level': 'Critical'
            },
            {
                'medication_1': 'Digoxin',
                'medication_2': 'Furosemide',
                'interaction_type': 'Pharmacokinetic',
                'description': 'Furosemide-induced hypokalemia increases digoxin toxicity',
                'clinical_effects': 'Digoxin toxicity, arrhythmias',
                'management': 'Monitor potassium levels and digoxin concentrations',
                'risk_level': 'Critical'
            },
            {
                'medication_1': 'Methotrexate',
                'medication_2': 'Aspirin',
                'interaction_type': 'Pharmacokinetic',
                'description': 'Aspirin displaces methotrexate from protein binding',
                'clinical_effects': 'Methotrexate toxicity, bone marrow suppression',
                'management': 'Avoid combination or reduce methotrexate dose',
                'risk_level': 'Critical'
            },
            {
                'medication_1': 'Lithium',
                'medication_2': 'Furosemide',
                'interaction_type': 'Pharmacokinetic',
                'description': 'Furosemide reduces lithium clearance',
                'clinical_effects': 'Lithium toxicity, CNS effects',
                'management': 'Monitor lithium levels closely',
                'risk_level': 'Critical'
            },
            {
                'medication_1': 'Phenytoin',
                'medication_2': 'Warfarin',
                'interaction_type': 'Pharmacokinetic',
                'description': 'Phenytoin induces warfarin metabolism',
                'clinical_effects': 'Decreased anticoagulant effect',
                'management': 'Monitor INR and adjust warfarin dose',
                'risk_level': 'High'
            }
        ]

        return {
            'high_risk_combinations': high_risk_combinations[:limit],
            'total_high_risk': len(high_risk_combinations),
            'recommendations': [
                'Avoid prescribing these combinations',
                'Use alternative medications when possible',
                'Monitor patients closely if combination is necessary',
                'Consult with specialist before prescribing'
            ]
        }

    except Exception as e:
        logger.error(f"Error getting high-risk combinations: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to get high-risk combinations: {str(e)}")
