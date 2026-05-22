#!/usr/bin/env python3
"""
Model Training Script for Pharmacy DSS
Trains ML models on real-world data with hyperparameter tuning
"""

import sys
import os
import logging
from pathlib import Path

# Add backend to path
backend_path = Path(__file__).parent
sys.path.insert(0, str(backend_path))

from train_models import RealWorldDataTrainer

def main():
    """Main training function"""
    print("="*60)
    print("PHARMACY DSS - MODEL TRAINING WITH REAL-WORLD DATA")
    print("="*60)
    print()

    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler('model_training.log')
        ]
    )

    logger = logging.getLogger(__name__)

    try:
        # Initialize trainer
        trainer = RealWorldDataTrainer()

        print("🚀 Starting model training process...")
        print("📊 This will download/generate real-world datasets and train ML models")
        print("⏱️  This process may take several minutes...")
        print()

        # Train all models
        results = trainer.train_all_models()

        print()
        print("="*60)
        print("✅ MODEL TRAINING COMPLETED SUCCESSFULLY!")
        print("="*60)

        # Display results
        for model_name, model_data in results.items():
            if model_data:
                print(f"\n📈 {model_name.upper().replace('_', ' ')} MODEL:")
                print(f"   Status: ✅ Trained Successfully")

                if 'accuracy' in model_data:
                    print(f"   Accuracy: {model_data['accuracy']:.3f}")
                if 'mae' in model_data:
                    print(f"   MAE: {model_data['mae']:.2f}")
                if 'r2' in model_data:
                    print(f"   R²: {model_data['r2']:.3f}")

                print(f"   Best Parameters: {model_data['best_params']}")
            else:
                print(f"\n❌ {model_name.upper().replace('_', ' ')} MODEL:")
                print(f"   Status: Failed to train")

        print(f"\n💾 Models saved to: {trainer.models_dir}")
        print("📋 Training report saved to: training_report.json")
        print("📝 Detailed logs saved to: model_training.log")

        print("\n🎯 Next Steps:")
        print("1. Start the backend server: python main.py")
        print("2. The trained models will be automatically loaded")
        print("3. Access the frontend at: http://localhost:3000")

    except Exception as e:
        logger.error(f"Training failed: {str(e)}")
        print(f"\n❌ Training failed: {str(e)}")
        print("Check model_training.log for detailed error information")
        sys.exit(1)

if __name__ == "__main__":
    main()
