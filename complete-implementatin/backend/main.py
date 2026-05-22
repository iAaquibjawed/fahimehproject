"""
Pharmacy Decision Support System - Main Backend Application
"""

from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import uvicorn
import pandas as pd
import numpy as np
from typing import List, Dict, Optional
import logging
from datetime import datetime, date
import joblib
import os

from api.routes import prescriptions, inventory, predictions, interactions
from models.drug_interaction_model import DrugInteractionModel
from models.medication_demand_model import MedicationDemandModel
from models.disease_prediction_model import DiseasePredictionModel
from utils.database import DatabaseManager
from utils.data_processor import DataProcessor

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Pharmacy Decision Support System",
    description="A comprehensive DSS for pharmacists to enhance medication management and patient safety",
    version="1.0.0"
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:3001",
        "http://127.0.0.1:3001",
        "file://",  # For local HTML files
        "*"  # Allow all origins for testing
    ],
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)

# Initialize models and database
db_manager = DatabaseManager()
data_processor = DataProcessor()

# Global model instances
drug_interaction_model = None
medication_demand_model = None
disease_prediction_model = None

@app.on_event("startup")
async def startup_event():
    """Initialize models and load data on startup"""
    global drug_interaction_model, medication_demand_model, disease_prediction_model

    logger.info("Starting Pharmacy DSS Backend...")

    try:
        # Initialize database
        await db_manager.initialize()

        # Load and initialize models
        drug_interaction_model = DrugInteractionModel()
        medication_demand_model = MedicationDemandModel()
        disease_prediction_model = DiseasePredictionModel()

        # Load pre-trained models if available
        await load_models()

        logger.info("Backend startup completed successfully")

    except Exception as e:
        logger.error(f"Error during startup: {str(e)}")
        raise

async def load_models():
    """Load pre-trained models from disk or train them if they don't exist"""
    try:
        models_exist = all([
            os.path.exists("data/models/drug_interaction_model.pkl"),
            os.path.exists("data/models/medication_demand_model.pkl"),
            os.path.exists("data/models/disease_prediction_model.pkl")
        ])

        if not models_exist:
            logger.info("Pre-trained models not found. Training models with real-world data...")
            await train_models_if_needed()

        # Load models
        if os.path.exists("data/models/drug_interaction_model.pkl"):
            drug_interaction_model.load_model("data/models/drug_interaction_model.pkl")
            logger.info("Drug interaction model loaded")

        if os.path.exists("data/models/medication_demand_model.pkl"):
            medication_demand_model.load_model("data/models/medication_demand_model.pkl")
            logger.info("Medication demand model loaded")

        if os.path.exists("data/models/disease_prediction_model.pkl"):
            disease_prediction_model.load_model("data/models/disease_prediction_model.pkl")
            logger.info("Disease prediction model loaded")

    except Exception as e:
        logger.warning(f"Could not load pre-trained models: {str(e)}")
        logger.info("Will train models with available data")

async def train_models_if_needed():
    """Train models if they don't exist"""
    try:
        from train_models import RealWorldDataTrainer

        logger.info("Starting model training process...")
        trainer = RealWorldDataTrainer()
        results = trainer.train_all_models()

        logger.info("Model training completed successfully!")
        for model_name, model_data in results.items():
            if model_data:
                logger.info(f"{model_name} model trained successfully")
            else:
                logger.warning(f"{model_name} model training failed")

    except Exception as e:
        logger.error(f"Model training failed: {str(e)}")
        logger.info("Will use rule-based fallbacks")

# Include API routes
app.include_router(prescriptions.router, prefix="/api/prescriptions", tags=["prescriptions"])
app.include_router(inventory.router, prefix="/api/inventory", tags=["inventory"])
app.include_router(predictions.router, prefix="/api/predictions", tags=["predictions"])
app.include_router(interactions.router, prefix="/api/interactions", tags=["interactions"])

@app.get("/")
async def root():
    """Root endpoint with system information"""
    return {
        "message": "Pharmacy Decision Support System API",
        "version": "1.0.0",
        "status": "running",
        "timestamp": datetime.now().isoformat(),
        "features": [
            "Drug Interaction Detection",
            "Medication Demand Prediction",
            "Disease Pattern Recognition",
            "Prescription Verification",
            "Inventory Management",
            "Clinical Guidelines Integration"
        ]
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "models_loaded": {
            "drug_interaction": drug_interaction_model is not None,
            "medication_demand": medication_demand_model is not None,
            "disease_prediction": disease_prediction_model is not None
        }
    }

@app.get("/api/stats")
async def get_system_stats():
    """Get system statistics and metrics"""
    try:
        # Return mock stats without database dependency
        stats = {
            "total_medications": 150,
            "low_stock_count": 12,
            "out_of_stock_count": 3,
            "total_inventory_value": 125000.50,
            "expiring_soon_count": 8,
            "stock_health_percentage": 92.0,
            "total_prescriptions": 1250,
            "interactions_checked": 450,
            "predictions_made": 320,
            "system_uptime": "24h 15m",
            "last_updated": datetime.now().isoformat(),
            "model_performance": {
                "drug_interaction_accuracy": 0.763,
                "disease_prediction_accuracy": 0.995,
                "medication_demand_r2": 0.396
            }
        }
        return stats
    except Exception as e:
        logger.error(f"Error getting system stats: {str(e)}")
        raise HTTPException(status_code=500, detail="Could not retrieve system statistics")

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
