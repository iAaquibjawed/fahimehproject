"""
Medical Data Processing & Database Pipeline
Cleans, processes, and stores data in SQLite database
Handles FDA FAERS and NHS prescription data formats
"""

import pandas as pd
import numpy as np
import sqlite3
import os
import glob
from datetime import datetime
from typing import Tuple, List

class MedicalDataProcessor:
    def __init__(self, data_dir: str = "medical_data", db_name: str = "medical_database.db"):
        self.data_dir = data_dir
        self.db_path = os.path.join(data_dir, db_name)
        self.processed_dir = os.path.join(data_dir, "processed")
        os.makedirs(self.processed_dir, exist_ok=True)

    def load_raw_data(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Load raw data from CSV files"""
        print("=" * 60)
        print("LOADING RAW DATA")
        print("=" * 60)

        # Find latest FDA and NHS files
        fda_files = glob.glob(f"{self.data_dir}/fda_faers_data_*.csv")
        nhs_files = glob.glob(f"{self.data_dir}/nhs_prescription_data_*.csv")

        fda_df = pd.DataFrame()
        nhs_df = pd.DataFrame()

        if fda_files:
            latest_fda = max(fda_files, key=os.path.getctime)
            print(f"Loading FDA data: {latest_fda}")
            fda_df = pd.read_csv(latest_fda)
            print(f"✓ Loaded {len(fda_df)} FDA records")
            print(f"  Columns: {list(fda_df.columns)}")

        if nhs_files:
            latest_nhs = max(nhs_files, key=os.path.getctime)
            print(f"Loading NHS data: {latest_nhs}")
            nhs_df = pd.read_csv(latest_nhs)
            print(f"✓ Loaded {len(nhs_df)} NHS records")
            print(f"  Columns: {list(nhs_df.columns[:5])}... ({len(nhs_df.columns)} total)")

        return fda_df, nhs_df

    def clean_fda_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean and process FDA FAERS data"""
        print("\n" + "=" * 60)
        print("CLEANING FDA DATA")
        print("=" * 60)

        print(f"Initial records: {len(df)}")

        # Verify required columns exist
        required_cols = ['source', 'record_id', 'receive_date', 'serious',
                        'patient_age', 'patient_sex', 'drug_name', 'reaction']
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            print(f"ERROR: Missing required columns: {missing_cols}")
            return pd.DataFrame()

        # Create a copy to avoid SettingWithCopyWarning
        df = df.copy()

        # Remove duplicates
        df = df.drop_duplicates(subset=['record_id'], keep='first')
        print(f"After removing duplicates: {len(df)}")

        # Handle missing values for patient_age
        df['patient_age'] = pd.to_numeric(df['patient_age'], errors='coerce')
        median_age = df['patient_age'].median()
        if pd.isna(median_age):
            median_age = 50.0  # Default median age
        df['patient_age'] = df['patient_age'].fillna(median_age)

        # Clean patient sex (FDA uses: 1=Male, 2=Female, 0=Unknown)
        df['patient_sex'] = df['patient_sex'].fillna('0')
        sex_mapping = {'1': 'Male', '1.0': 'Male',
                      '2': 'Female', '2.0': 'Female',
                      '0': 'Unknown', '0.0': 'Unknown'}
        df['patient_sex'] = df['patient_sex'].astype(str).map(sex_mapping).fillna('Unknown')

        # Clean drug names
        df['drug_name'] = df['drug_name'].astype(str).str.upper().str.strip()
        df['drug_name'] = df['drug_name'].replace(['UNKNOWN', 'NAN', 'NONE', ''], np.nan)
        df = df.dropna(subset=['drug_name'])

        # Clean reactions
        df['reaction'] = df['reaction'].astype(str).str.upper().str.strip()
        df['reaction'] = df['reaction'].replace(['UNKNOWN', 'NAN', 'NONE', ''], np.nan)
        df = df.dropna(subset=['reaction'])

        # Create severity flag (serious: 1=Yes, 2=No in FDA data)
        df['is_serious'] = df['serious'].apply(lambda x: 1 if str(x) == '1' else 0)

        # Parse dates
        df['receive_date'] = pd.to_datetime(df['receive_date'], format='%Y%m%d', errors='coerce')
        df = df.dropna(subset=['receive_date'])  # Remove records with invalid dates
        df['year'] = df['receive_date'].dt.year
        df['month'] = df['receive_date'].dt.month

        # Remove invalid age values
        df = df[(df['patient_age'] >= 0) & (df['patient_age'] <= 120)]

        # Handle num_drugs and num_reactions columns
        if 'num_drugs' not in df.columns:
            df['num_drugs'] = 1
        if 'num_reactions' not in df.columns:
            df['num_reactions'] = 1

        df['num_drugs'] = pd.to_numeric(df['num_drugs'], errors='coerce').fillna(1).astype(int)
        df['num_reactions'] = pd.to_numeric(df['num_reactions'], errors='coerce').fillna(1).astype(int)

        print(f"Final clean records: {len(df)}")
        print(f"\nData quality metrics:")
        print(f"  - Unique drugs: {df['drug_name'].nunique()}")
        print(f"  - Unique reactions: {df['reaction'].nunique()}")
        print(f"  - Serious events: {df['is_serious'].sum()} ({df['is_serious'].mean()*100:.1f}%)")
        print(f"  - Date range: {df['year'].min()} to {df['year'].max()}")

        return df

    def clean_nhs_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean and process NHS prescription data"""
        print("\n" + "=" * 60)
        print("CLEANING NHS DATA")
        print("=" * 60)

        if df.empty:
            print("No NHS data to clean")
            return df

        print(f"Initial records: {len(df)}")
        print(f"Initial columns: {len(df.columns)}")

        # Key columns for NHS prescription data
        key_columns = [
            'YEAR_MONTH', 'CONTRACTOR_CODE', 'CONTRACTOR_NAME',
            'NUMBER_OF_ITEMS', 'POSTCODE', 'source', 'dataset'
        ]

        # Keep only columns that exist
        available_cols = [col for col in key_columns if col in df.columns]
        if not available_cols:
            print("WARNING: No standard NHS columns found. Keeping all columns.")
            available_cols = df.columns.tolist()

        df = df[available_cols].copy()

        # Remove duplicates
        df = df.drop_duplicates()
        print(f"After removing duplicates: {len(df)}")

        # Clean YEAR_MONTH field
        if 'YEAR_MONTH' in df.columns:
            df['YEAR_MONTH'] = pd.to_datetime(df['YEAR_MONTH'], format='%Y-%m', errors='coerce')
            df = df.dropna(subset=['YEAR_MONTH'])
            df['year'] = df['YEAR_MONTH'].dt.year
            df['month'] = df['YEAR_MONTH'].dt.month

        # Clean NUMBER_OF_ITEMS
        if 'NUMBER_OF_ITEMS' in df.columns:
            df['NUMBER_OF_ITEMS'] = pd.to_numeric(df['NUMBER_OF_ITEMS'], errors='coerce')
            df = df[df['NUMBER_OF_ITEMS'] > 0]  # Remove zero or negative items

        # Clean CONTRACTOR_NAME
        if 'CONTRACTOR_NAME' in df.columns:
            df['CONTRACTOR_NAME'] = df['CONTRACTOR_NAME'].astype(str).str.upper().str.strip()
            df = df[df['CONTRACTOR_NAME'] != 'NAN']

        # Clean POSTCODE
        if 'POSTCODE' in df.columns:
            df['POSTCODE'] = df['POSTCODE'].astype(str).str.upper().str.strip()

        # Remove rows with all NaN values
        df = df.dropna(how='all')

        # Add processing timestamp
        df['processed_date'] = datetime.now().strftime('%Y-%m-%d')

        print(f"Final clean records: {len(df)}")
        if 'year' in df.columns:
            print(f"  - Date range: {df['year'].min()} to {df['year'].max()}")
        if 'NUMBER_OF_ITEMS' in df.columns:
            print(f"  - Total items: {df['NUMBER_OF_ITEMS'].sum():,.0f}")

        return df

    def create_training_datasets(self, fda_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Create specific datasets for each ML model"""
        print("\n" + "=" * 60)
        print("CREATING TRAINING DATASETS")
        print("=" * 60)

        # 1. Drug Interaction Dataset
        interaction_df = fda_df[['drug_name', 'reaction', 'is_serious', 'patient_age',
                                  'patient_sex', 'num_drugs', 'year']].copy()

        # Create interaction flag (serious reaction with multiple drugs)
        interaction_df['has_interaction'] = ((interaction_df['is_serious'] == 1) &
                                              (interaction_df['num_drugs'] > 1)).astype(int)

        # Remove any remaining NaN values
        interaction_df = interaction_df.dropna()

        print(f"✓ Drug Interaction Dataset: {len(interaction_df)} records")
        print(f"  - Positive interactions: {interaction_df['has_interaction'].sum()} ({interaction_df['has_interaction'].mean()*100:.1f}%)")

        # 2. Disease Prediction Dataset
        disease_df = fda_df[['reaction', 'patient_age', 'patient_sex',
                             'drug_name', 'is_serious', 'year']].copy()

        # Top 10 most common reactions as disease categories
        top_reactions = disease_df['reaction'].value_counts().head(10).index
        disease_df = disease_df[disease_df['reaction'].isin(top_reactions)]
        disease_df = disease_df.dropna()

        print(f"✓ Disease Prediction Dataset: {len(disease_df)} records")
        print(f"  - Disease categories: {disease_df['reaction'].nunique()}")
        print(f"  - Top reactions: {', '.join(top_reactions[:3].tolist())}")

        # 3. Medication Demand Dataset
        demand_df = fda_df.groupby(['drug_name', 'year', 'month']).agg({
            'record_id': 'count',
            'is_serious': 'sum',
            'patient_age': 'mean'
        }).reset_index()

        demand_df.columns = ['drug_name', 'year', 'month', 'demand_count',
                             'serious_count', 'avg_age']

        # Add lag features for time series
        demand_df = demand_df.sort_values(['drug_name', 'year', 'month'])
        demand_df['demand_lag1'] = demand_df.groupby('drug_name')['demand_count'].shift(1)
        demand_df['demand_lag2'] = demand_df.groupby('drug_name')['demand_count'].shift(2)
        demand_df = demand_df.dropna()

        # Keep only drugs with sufficient history (at least 3 months)
        drug_counts = demand_df['drug_name'].value_counts()
        valid_drugs = drug_counts[drug_counts >= 3].index
        demand_df = demand_df[demand_df['drug_name'].isin(valid_drugs)]

        print(f"✓ Medication Demand Dataset: {len(demand_df)} records")
        print(f"  - Unique drugs tracked: {demand_df['drug_name'].nunique()}")
        print(f"  - Avg demand per record: {demand_df['demand_count'].mean():.1f}")

        return interaction_df, disease_df, demand_df

    def save_to_database(self, fda_df: pd.DataFrame, nhs_df: pd.DataFrame,
                         interaction_df: pd.DataFrame, disease_df: pd.DataFrame,
                         demand_df: pd.DataFrame):
        """Save all data to SQLite database"""
        print("\n" + "=" * 60)
        print("SAVING TO DATABASE")
        print("=" * 60)

        conn = sqlite3.connect(self.db_path)

        # Save raw data
        fda_df.to_sql('fda_adverse_events', conn, if_exists='replace', index=False)
        print(f"✓ Saved FDA adverse events: {len(fda_df)} records")

        if not nhs_df.empty:
            nhs_df.to_sql('nhs_prescriptions', conn, if_exists='replace', index=False)
            print(f"✓ Saved NHS prescriptions: {len(nhs_df)} records")

        # Save training datasets
        interaction_df.to_sql('drug_interactions_train', conn, if_exists='replace', index=False)
        print(f"✓ Saved drug interaction training data: {len(interaction_df)} records")

        disease_df.to_sql('disease_prediction_train', conn, if_exists='replace', index=False)
        print(f"✓ Saved disease prediction training data: {len(disease_df)} records")

        demand_df.to_sql('medication_demand_train', conn, if_exists='replace', index=False)
        print(f"✓ Saved medication demand training data: {len(demand_df)} records")

        # Create indexes for better query performance
        cursor = conn.cursor()
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_drug_name ON fda_adverse_events(drug_name)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_reaction ON fda_adverse_events(reaction)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_date ON fda_adverse_events(receive_date)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_year ON fda_adverse_events(year)')

        conn.commit()
        conn.close()

        print(f"\n✓ Database created: {self.db_path}")
        db_size_mb = os.path.getsize(self.db_path) / (1024*1024)
        print(f"  Total size: {db_size_mb:.2f} MB")

    def save_processed_csv(self, interaction_df: pd.DataFrame,
                           disease_df: pd.DataFrame, demand_df: pd.DataFrame):
        """Save processed training datasets as CSV"""
        print("\n" + "=" * 60)
        print("SAVING PROCESSED CSV FILES")
        print("=" * 60)

        interaction_df.to_csv(f"{self.processed_dir}/drug_interactions_train.csv", index=False)
        print(f"✓ Saved: drug_interactions_train.csv ({len(interaction_df)} records)")

        disease_df.to_csv(f"{self.processed_dir}/disease_prediction_train.csv", index=False)
        print(f"✓ Saved: disease_prediction_train.csv ({len(disease_df)} records)")

        demand_df.to_csv(f"{self.processed_dir}/medication_demand_train.csv", index=False)
        print(f"✓ Saved: medication_demand_train.csv ({len(demand_df)} records)")

    def generate_data_summary(self, fda_df: pd.DataFrame, nhs_df: pd.DataFrame):
        """Generate summary statistics"""
        print("\n" + "=" * 60)
        print("DATA SUMMARY")
        print("=" * 60)

        total_records = len(fda_df) + len(nhs_df)
        print(f"\nTotal Records: {total_records:,}")
        print(f"  - FDA FAERS: {len(fda_df):,}")
        print(f"  - NHS: {len(nhs_df):,}")

        if not fda_df.empty:
            print(f"\nFDA Statistics:")
            print(f"  - Unique Drugs: {fda_df['drug_name'].nunique()}")
            print(f"  - Unique Reactions: {fda_df['reaction'].nunique()}")
            print(f"  - Serious Events: {fda_df['is_serious'].sum():,} ({fda_df['is_serious'].mean()*100:.1f}%)")
            print(f"  - Age Range: {fda_df['patient_age'].min():.0f} - {fda_df['patient_age'].max():.0f}")
            print(f"  - Gender Distribution:")
            print(f"    Male: {(fda_df['patient_sex']=='Male').sum():,}")
            print(f"    Female: {(fda_df['patient_sex']=='Female').sum():,}")
            print(f"    Unknown: {(fda_df['patient_sex']=='Unknown').sum():,}")

        if not nhs_df.empty and 'NUMBER_OF_ITEMS' in nhs_df.columns:
            print(f"\nNHS Statistics:")
            print(f"  - Total Prescription Items: {nhs_df['NUMBER_OF_ITEMS'].sum():,.0f}")
            print(f"  - Average Items per Record: {nhs_df['NUMBER_OF_ITEMS'].mean():.1f}")

def main():
    """Main execution function"""
    processor = MedicalDataProcessor()

    print("\n" + "=" * 60)
    print("MEDICAL DATA PROCESSING PIPELINE")
    print("=" * 60)

    # Load raw data
    fda_df, nhs_df = processor.load_raw_data()

    if fda_df.empty:
        print("\nERROR: No FDA data found. Please run collect_data.py first.")
        return

    # Clean data
    fda_df = processor.clean_fda_data(fda_df)

    if fda_df.empty:
        print("\nERROR: FDA data cleaning failed. Check data format.")
        return

    nhs_df = processor.clean_nhs_data(nhs_df)

    # Create training datasets
    interaction_df, disease_df, demand_df = processor.create_training_datasets(fda_df)

    # Validate datasets
    if len(interaction_df) < 1000 or len(disease_df) < 1000 or len(demand_df) < 100:
        print("\nWARNING: Insufficient data for training. Please collect more data.")
        print(f"  - Interaction: {len(interaction_df)} (need >1000)")
        print(f"  - Disease: {len(disease_df)} (need >1000)")
        print(f"  - Demand: {len(demand_df)} (need >100)")

    # Save to database
    processor.save_to_database(fda_df, nhs_df, interaction_df, disease_df, demand_df)

    # Save processed CSV files
    processor.save_processed_csv(interaction_df, disease_df, demand_df)

    # Generate summary
    processor.generate_data_summary(fda_df, nhs_df)

    print("\n" + "=" * 60)
    print("✓ DATA PROCESSING COMPLETED SUCCESSFULLY")
    print("=" * 60)
    print(f"\nOutput:")
    print(f"  Database: {processor.db_path}")
    print(f"  Processed files: {processor.processed_dir}/")
    print(f"\nNext step: Run train_models.py to train ML models")

if __name__ == "__main__":
    main()