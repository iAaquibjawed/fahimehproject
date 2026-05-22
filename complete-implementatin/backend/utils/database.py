"""
Database Manager for Pharmacy DSS
Handles all database operations and data management
"""

import sqlite3
import pandas as pd
import logging
from typing import List, Dict, Optional, Any
from datetime import datetime, date
import json
import os

logger = logging.getLogger(__name__)

class DatabaseManager:
    def __init__(self, db_path: str = "data/pharmacy_dss.db"):
        self.db_path = db_path
        self.connection = None

    async def initialize(self):
        """Initialize database and create tables"""
        try:
            # Ensure data directory exists
            os.makedirs(os.path.dirname(self.db_path), exist_ok=True)

            self.connection = sqlite3.connect(self.db_path)
            self.connection.row_factory = sqlite3.Row

            await self.create_tables()
            await self.insert_sample_data()

            logger.info("Database initialized successfully")

        except Exception as e:
            logger.error(f"Database initialization failed: {str(e)}")
            raise

    async def create_tables(self):
        """Create all necessary database tables"""
        cursor = self.connection.cursor()

        # Patients table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS patients (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                patient_id TEXT UNIQUE NOT NULL,
                first_name TEXT NOT NULL,
                last_name TEXT NOT NULL,
                date_of_birth DATE NOT NULL,
                gender TEXT NOT NULL,
                phone TEXT,
                email TEXT,
                address TEXT,
                allergies TEXT,  -- JSON string of allergies
                medical_history TEXT,  -- JSON string of medical conditions
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Medications table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS medications (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                medication_id TEXT UNIQUE NOT NULL,
                name TEXT NOT NULL,
                generic_name TEXT,
                drug_class TEXT,
                dosage_form TEXT,
                strength TEXT,
                manufacturer TEXT,
                description TEXT,
                contraindications TEXT,  -- JSON string
                side_effects TEXT,  -- JSON string
                interactions TEXT,  -- JSON string
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Prescriptions table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS prescriptions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                prescription_id TEXT UNIQUE NOT NULL,
                patient_id TEXT NOT NULL,
                medication_id TEXT NOT NULL,
                dosage TEXT NOT NULL,
                frequency TEXT NOT NULL,
                duration TEXT NOT NULL,
                quantity INTEGER NOT NULL,
                prescribed_by TEXT NOT NULL,
                prescription_date DATE NOT NULL,
                status TEXT DEFAULT 'active',
                notes TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (patient_id) REFERENCES patients (patient_id),
                FOREIGN KEY (medication_id) REFERENCES medications (medication_id)
            )
        """)

        # Inventory table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS inventory (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                medication_id TEXT NOT NULL,
                current_stock INTEGER NOT NULL,
                minimum_stock INTEGER NOT NULL,
                maximum_stock INTEGER NOT NULL,
                unit_cost DECIMAL(10,2),
                supplier TEXT,
                last_restocked DATE,
                expiry_date DATE,
                batch_number TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (medication_id) REFERENCES medications (medication_id)
            )
        """)

        # Drug interactions table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS drug_interactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                medication_1 TEXT NOT NULL,
                medication_2 TEXT NOT NULL,
                interaction_type TEXT NOT NULL,
                severity TEXT NOT NULL,
                description TEXT NOT NULL,
                clinical_effects TEXT,
                management TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Disease patterns table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS disease_patterns (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                disease_name TEXT NOT NULL,
                common_medications TEXT,  -- JSON string
                symptoms TEXT,  -- JSON string
                age_group TEXT,
                gender_preference TEXT,
                seasonal_pattern TEXT,
                prevalence_score DECIMAL(3,2),
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # System logs table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS system_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                log_type TEXT NOT NULL,
                message TEXT NOT NULL,
                severity TEXT NOT NULL,
                user_id TEXT,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        self.connection.commit()
        logger.info("Database tables created successfully")

    async def insert_sample_data(self):
        """Insert sample data for testing and demonstration"""
        cursor = self.connection.cursor()

        # Check if data already exists
        cursor.execute("SELECT COUNT(*) FROM medications")
        if cursor.fetchone()[0] > 0:
            logger.info("Sample data already exists")
            return

        # Sample medications
        sample_medications = [
            ("MED001", "Aspirin", "Acetylsalicylic acid", "NSAID", "Tablet", "100mg", "Bayer", "Pain relief and anti-inflammatory"),
            ("MED002", "Metformin", "Metformin hydrochloride", "Antidiabetic", "Tablet", "500mg", "Generic", "Type 2 diabetes management"),
            ("MED003", "Lisinopril", "Lisinopril", "ACE Inhibitor", "Tablet", "10mg", "Generic", "Hypertension and heart failure"),
            ("MED004", "Atorvastatin", "Atorvastatin calcium", "Statin", "Tablet", "20mg", "Generic", "Cholesterol management"),
            ("MED005", "Omeprazole", "Omeprazole", "PPI", "Capsule", "20mg", "Generic", "Gastric acid suppression")
        ]

        cursor.executemany("""
            INSERT INTO medications (medication_id, name, generic_name, drug_class, dosage_form, strength, manufacturer, description)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, sample_medications)

        # Sample patients
        sample_patients = [
            ("PAT001", "John", "Doe", "1980-05-15", "Male", "555-0123", "john.doe@email.com", "123 Main St", '["Penicillin", "Sulfa"]', '["Hypertension", "Diabetes"]'),
            ("PAT002", "Jane", "Smith", "1975-08-22", "Female", "555-0456", "jane.smith@email.com", "456 Oak Ave", '["Latex"]', '["Asthma", "High Cholesterol"]'),
            ("PAT003", "Bob", "Johnson", "1990-12-03", "Male", "555-0789", "bob.johnson@email.com", "789 Pine Rd", '[]', '["Migraine"]')
        ]

        cursor.executemany("""
            INSERT INTO patients (patient_id, first_name, last_name, date_of_birth, gender, phone, email, address, allergies, medical_history)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, sample_patients)

        # Sample inventory
        sample_inventory = [
            ("MED001", 150, 50, 200, 0.15, "Pharma Supply Co", "2024-01-15", "2025-12-31", "BATCH001"),
            ("MED002", 200, 100, 300, 0.25, "Med Supply Ltd", "2024-01-20", "2025-06-30", "BATCH002"),
            ("MED003", 180, 75, 250, 0.30, "Health Distributors", "2024-01-18", "2025-09-15", "BATCH003"),
            ("MED004", 120, 60, 180, 0.45, "Pharma Supply Co", "2024-01-22", "2025-11-20", "BATCH004"),
            ("MED005", 90, 40, 150, 0.35, "Med Supply Ltd", "2024-01-25", "2025-08-10", "BATCH005")
        ]

        cursor.executemany("""
            INSERT INTO inventory (medication_id, current_stock, minimum_stock, maximum_stock, unit_cost, supplier, last_restocked, expiry_date, batch_number)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, sample_inventory)

        # Sample drug interactions
        sample_interactions = [
            ("MED001", "MED003", "Pharmacodynamic", "Moderate", "Increased bleeding risk", "May increase risk of bleeding", "Monitor for bleeding signs"),
            ("MED002", "MED004", "Pharmacokinetic", "Mild", "Potential interaction", "May affect drug levels", "Monitor blood glucose"),
            ("MED003", "MED005", "Pharmacodynamic", "Severe", "Increased potassium levels", "Risk of hyperkalemia", "Monitor potassium levels")
        ]

        cursor.executemany("""
            INSERT INTO drug_interactions (medication_1, medication_2, interaction_type, severity, description, clinical_effects, management)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, sample_interactions)

        # Sample disease patterns
        sample_diseases = [
            ("Hypertension", '["MED003", "MED001"]', '["High blood pressure", "Headaches"]', "Adult", "Both", "Year-round", 0.85),
            ("Diabetes Type 2", '["MED002"]', '["Increased thirst", "Frequent urination", "Fatigue"]', "Adult", "Both", "Year-round", 0.75),
            ("High Cholesterol", '["MED004"]', '["Chest pain", "Fatigue"]', "Adult", "Both", "Year-round", 0.70),
            ("Gastric Ulcer", '["MED005"]', '["Stomach pain", "Nausea", "Heartburn"]', "Adult", "Both", "Year-round", 0.60)
        ]

        cursor.executemany("""
            INSERT INTO disease_patterns (disease_name, common_medications, symptoms, age_group, gender_preference, seasonal_pattern, prevalence_score)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, sample_diseases)

        self.connection.commit()
        logger.info("Sample data inserted successfully")

    async def get_system_stats(self) -> Dict[str, Any]:
        """Get system statistics"""
        cursor = self.connection.cursor()

        stats = {}

        # Count records in each table
        tables = ["patients", "medications", "prescriptions", "inventory", "drug_interactions", "disease_patterns"]
        for table in tables:
            cursor.execute(f"SELECT COUNT(*) FROM {table}")
            stats[f"{table}_count"] = cursor.fetchone()[0]

        # Get low stock medications
        cursor.execute("""
            SELECT COUNT(*) FROM inventory
            WHERE current_stock <= minimum_stock
        """)
        stats["low_stock_count"] = cursor.fetchone()[0]

        # Get recent prescriptions (last 30 days)
        cursor.execute("""
            SELECT COUNT(*) FROM prescriptions
            WHERE prescription_date >= date('now', '-30 days')
        """)
        stats["recent_prescriptions"] = cursor.fetchone()[0]

        return stats

    def close(self):
        """Close database connection"""
        if self.connection:
            self.connection.close()
            logger.info("Database connection closed")
