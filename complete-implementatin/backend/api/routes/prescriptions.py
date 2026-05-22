"""
Prescription Management API Routes
Handles prescription verification, creation, and management
"""

from fastapi import APIRouter, HTTPException, Depends
from pydantic import BaseModel
from typing import List, Dict, Optional
from datetime import datetime, date
import logging

from utils.database import DatabaseManager
from models.drug_interaction_model import DrugInteractionModel

logger = logging.getLogger(__name__)
router = APIRouter()

# Pydantic models
class PrescriptionCreate(BaseModel):
    patient_id: str
    medication_id: str
    dosage: str
    frequency: str
    duration: str
    quantity: int
    prescribed_by: str
    prescription_date: date
    notes: Optional[str] = None

class PrescriptionUpdate(BaseModel):
    dosage: Optional[str] = None
    frequency: Optional[str] = None
    duration: Optional[str] = None
    quantity: Optional[int] = None
    status: Optional[str] = None
    notes: Optional[str] = None

class PrescriptionVerification(BaseModel):
    prescription_id: str
    patient_id: str
    medication_id: str
    dosage: str
    frequency: str
    duration: str
    quantity: int

class PrescriptionResponse(BaseModel):
    prescription_id: str
    patient_id: str
    medication_id: str
    dosage: str
    frequency: str
    duration: str
    quantity: int
    prescribed_by: str
    prescription_date: date
    status: str
    notes: Optional[str] = None
    created_at: datetime

# Dependency to get database manager
def get_db_manager():
    return DatabaseManager()

# Dependency to get drug interaction model
def get_drug_interaction_model():
    return DrugInteractionModel()

@router.post("/", response_model=PrescriptionResponse)
async def create_prescription(
    prescription: PrescriptionCreate,
    db_manager: DatabaseManager = Depends(get_db_manager)
):
    """Create a new prescription"""
    try:
        # Generate prescription ID
        prescription_id = f"RX{datetime.now().strftime('%Y%m%d%H%M%S')}"

        # Insert prescription into database
        cursor = db_manager.connection.cursor()
        cursor.execute("""
            INSERT INTO prescriptions (
                prescription_id, patient_id, medication_id, dosage, frequency,
                duration, quantity, prescribed_by, prescription_date, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            prescription_id, prescription.patient_id, prescription.medication_id,
            prescription.dosage, prescription.frequency, prescription.duration,
            prescription.quantity, prescription.prescribed_by, prescription.prescription_date,
            prescription.notes
        ))

        db_manager.connection.commit()

        # Return created prescription
        cursor.execute("""
            SELECT * FROM prescriptions WHERE prescription_id = ?
        """, (prescription_id,))

        result = cursor.fetchone()
        if result:
            return PrescriptionResponse(**dict(result))
        else:
            raise HTTPException(status_code=500, detail="Failed to retrieve created prescription")

    except Exception as e:
        logger.error(f"Error creating prescription: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to create prescription: {str(e)}")

@router.get("/", response_model=List[PrescriptionResponse])
async def get_prescriptions(
    patient_id: Optional[str] = None,
    status: Optional[str] = None,
    limit: int = 100,
    db_manager: DatabaseManager = Depends(get_db_manager)
):
    """Get prescriptions with optional filtering"""
    try:
        cursor = db_manager.connection.cursor()

        query = "SELECT * FROM prescriptions WHERE 1=1"
        params = []

        if patient_id:
            query += " AND patient_id = ?"
            params.append(patient_id)

        if status:
            query += " AND status = ?"
            params.append(status)

        query += " ORDER BY prescription_date DESC LIMIT ?"
        params.append(limit)

        cursor.execute(query, params)
        results = cursor.fetchall()

        return [PrescriptionResponse(**dict(row)) for row in results]

    except Exception as e:
        logger.error(f"Error getting prescriptions: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to get prescriptions: {str(e)}")

@router.get("/{prescription_id}", response_model=PrescriptionResponse)
async def get_prescription(
    prescription_id: str,
    db_manager: DatabaseManager = Depends(get_db_manager)
):
    """Get a specific prescription by ID"""
    try:
        cursor = db_manager.connection.cursor()
        cursor.execute("""
            SELECT * FROM prescriptions WHERE prescription_id = ?
        """, (prescription_id,))

        result = cursor.fetchone()
        if result:
            return PrescriptionResponse(**dict(result))
        else:
            raise HTTPException(status_code=404, detail="Prescription not found")

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting prescription: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to get prescription: {str(e)}")

@router.put("/{prescription_id}", response_model=PrescriptionResponse)
async def update_prescription(
    prescription_id: str,
    prescription_update: PrescriptionUpdate,
    db_manager: DatabaseManager = Depends(get_db_manager)
):
    """Update a prescription"""
    try:
        cursor = db_manager.connection.cursor()

        # Build update query dynamically
        update_fields = []
        params = []

        for field, value in prescription_update.dict(exclude_unset=True).items():
            update_fields.append(f"{field} = ?")
            params.append(value)

        if not update_fields:
            raise HTTPException(status_code=400, detail="No fields to update")

        params.append(prescription_id)

        query = f"""
            UPDATE prescriptions
            SET {', '.join(update_fields)}, updated_at = CURRENT_TIMESTAMP
            WHERE prescription_id = ?
        """

        cursor.execute(query, params)
        db_manager.connection.commit()

        if cursor.rowcount == 0:
            raise HTTPException(status_code=404, detail="Prescription not found")

        # Return updated prescription
        cursor.execute("""
            SELECT * FROM prescriptions WHERE prescription_id = ?
        """, (prescription_id,))

        result = cursor.fetchone()
        return PrescriptionResponse(**dict(result))

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error updating prescription: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to update prescription: {str(e)}")

@router.post("/verify")
async def verify_prescription(
    verification: PrescriptionVerification,
    db_manager: DatabaseManager = Depends(get_db_manager),
    interaction_model: DrugInteractionModel = Depends(get_drug_interaction_model)
):
    """Verify a prescription for accuracy and potential issues"""
    try:
        verification_results = {
            'prescription_id': verification.prescription_id,
            'verification_status': 'passed',
            'warnings': [],
            'errors': [],
            'recommendations': []
        }

        # Check patient information
        cursor = db_manager.connection.cursor()
        cursor.execute("""
            SELECT * FROM patients WHERE patient_id = ?
        """, (verification.patient_id,))

        patient = cursor.fetchone()
        if not patient:
            verification_results['errors'].append("Patient not found")
            verification_results['verification_status'] = 'failed'
        else:
            # Check patient allergies
            if patient['allergies']:
                allergies = eval(patient['allergies']) if isinstance(patient['allergies'], str) else patient['allergies']
                verification_results['warnings'].append(f"Patient has allergies: {', '.join(allergies)}")

        # Check medication information
        cursor.execute("""
            SELECT * FROM medications WHERE medication_id = ?
        """, (verification.medication_id,))

        medication = cursor.fetchone()
        if not medication:
            verification_results['errors'].append("Medication not found")
            verification_results['verification_status'] = 'failed'
        else:
            # Check contraindications
            if medication['contraindications']:
                verification_results['warnings'].append(f"Medication has contraindications: {medication['contraindications']}")

        # Check for drug interactions with existing prescriptions
        cursor.execute("""
            SELECT m.drug_class, m.name
            FROM prescriptions p
            JOIN medications m ON p.medication_id = m.medication_id
            WHERE p.patient_id = ? AND p.status = 'active'
        """, (verification.patient_id,))

        existing_medications = cursor.fetchall()

        for existing_med in existing_medications:
            interaction_result = interaction_model.predict_interaction(
                medication_1=medication['name'],
                medication_2=existing_med['name'],
                drug_class_1=medication['drug_class'],
                drug_class_2=existing_med['drug_class']
            )

            if interaction_result['interaction_severity'] != 'None':
                verification_results['warnings'].append(
                    f"Drug interaction with {existing_med['name']}: {interaction_result['description']}"
                )

                if interaction_result['interaction_severity'] == 'Severe':
                    verification_results['errors'].append(
                        f"Severe interaction with {existing_med['name']}: {interaction_result['description']}"
                    )
                    verification_results['verification_status'] = 'failed'

        # Check dosage appropriateness
        if verification.quantity > 100:
            verification_results['warnings'].append("Large quantity prescribed - verify appropriateness")

        # Check duration
        if verification.duration and 'month' in verification.duration.lower():
            verification_results['warnings'].append("Long-term prescription - monitor patient closely")

        # Generate recommendations
        if verification_results['warnings']:
            verification_results['recommendations'].append("Review warnings before dispensing")

        if verification_results['errors']:
            verification_results['recommendations'].append("Do not dispense until errors are resolved")

        return verification_results

    except Exception as e:
        logger.error(f"Error verifying prescription: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to verify prescription: {str(e)}")

@router.get("/patient/{patient_id}/history")
async def get_patient_prescription_history(
    patient_id: str,
    limit: int = 50,
    db_manager: DatabaseManager = Depends(get_db_manager)
):
    """Get prescription history for a patient"""
    try:
        cursor = db_manager.connection.cursor()
        cursor.execute("""
            SELECT p.*, m.name as medication_name, m.drug_class
            FROM prescriptions p
            JOIN medications m ON p.medication_id = m.medication_id
            WHERE p.patient_id = ?
            ORDER BY p.prescription_date DESC
            LIMIT ?
        """, (patient_id, limit))

        results = cursor.fetchall()

        history = []
        for row in results:
            history.append({
                'prescription_id': row['prescription_id'],
                'medication_name': row['medication_name'],
                'drug_class': row['drug_class'],
                'dosage': row['dosage'],
                'frequency': row['frequency'],
                'duration': row['duration'],
                'quantity': row['quantity'],
                'prescribed_by': row['prescribed_by'],
                'prescription_date': row['prescription_date'],
                'status': row['status'],
                'notes': row['notes']
            })

        return {
            'patient_id': patient_id,
            'prescription_count': len(history),
            'prescriptions': history
        }

    except Exception as e:
        logger.error(f"Error getting patient prescription history: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to get prescription history: {str(e)}")

@router.delete("/{prescription_id}")
async def delete_prescription(
    prescription_id: str,
    db_manager: DatabaseManager = Depends(get_db_manager)
):
    """Delete a prescription (soft delete by changing status)"""
    try:
        cursor = db_manager.connection.cursor()
        cursor.execute("""
            UPDATE prescriptions
            SET status = 'cancelled', updated_at = CURRENT_TIMESTAMP
            WHERE prescription_id = ?
        """, (prescription_id,))

        db_manager.connection.commit()

        if cursor.rowcount == 0:
            raise HTTPException(status_code=404, detail="Prescription not found")

        return {"message": "Prescription cancelled successfully"}

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error deleting prescription: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to delete prescription: {str(e)}")
