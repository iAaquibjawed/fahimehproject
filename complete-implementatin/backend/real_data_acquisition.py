"""
Real Data Acquisition System for Pharmacy DSS
ONLY works with actual APIs and real medical data sources
NO synthetic data generation
"""

import os
import requests
import pandas as pd
import numpy as np
import json
import logging
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
import zipfile
import io
from pathlib import Path
import time
import sqlite3
from dataclasses import dataclass

logger = logging.getLogger(__name__)

@dataclass
class DataSource:
    name: str
    url: str
    api_key_required: bool = False
    api_key_env: str = ""
    description: str = ""
    data_type: str = ""

class RealDataAcquisition:
    def __init__(self, data_dir: str = "data/real_data"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)

        # Initialize data sources
        self.data_sources = self._initialize_data_sources()

        # API keys from environment variables
        self.api_keys = {
            'kaggle': os.getenv('KAGGLE_API_KEY'),
            'nhs': os.getenv('NHS_API_KEY'),
            'fda': os.getenv('FDA_API_KEY'),
            'github': os.getenv('GITHUB_TOKEN')
        }

        logger.info(f"Real data acquisition initialized. Data directory: {self.data_dir}")
        logger.info(f"API keys available: {[k for k, v in self.api_keys.items() if v]}")

    def _initialize_data_sources(self) -> Dict[str, DataSource]:
        """Initialize all available real data sources"""
        sources = {
            # NHS Data Sources
            'nhs_prescriptions': DataSource(
                name="NHS Prescriptions",
                url="https://opendata.nhsbsa.net/api/3/action/datastore_search",
                api_key_required=False,
                description="NHS prescription data from NHS Business Services Authority",
                data_type="prescriptions"
            ),

            'nhs_drugs': DataSource(
                name="NHS Drug Database",
                url="https://dmd.nhs.uk/",
                api_key_required=False,
                description="NHS Dictionary of Medicines and Devices",
                data_type="drugs"
            ),

            # Kaggle Medical Datasets
            'kaggle_drug_interactions': DataSource(
                name="Drug Interactions Dataset",
                url="https://www.kaggle.com/datasets/jessicali9530/kuc-hackathon-winter-2018",
                api_key_required=True,
                api_key_env="KAGGLE_API_KEY",
                description="Drug interaction data from Kaggle",
                data_type="interactions"
            ),

            'kaggle_diseases': DataSource(
                name="Disease Symptoms Dataset",
                url="https://www.kaggle.com/datasets/itachi9604/disease-symptom-description-dataset",
                api_key_required=True,
                api_key_env="KAGGLE_API_KEY",
                description="Disease and symptoms dataset",
                data_type="diseases"
            ),

            'kaggle_prescriptions': DataSource(
                name="Prescription Patterns Dataset",
                url="https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset",
                api_key_required=True,
                api_key_env="KAGGLE_API_KEY",
                description="Prescription and medical patterns",
                data_type="prescriptions"
            ),

            # FDA Data Sources
            'fda_faers': DataSource(
                name="FDA FAERS",
                url="https://api.fda.gov/drug/event.json",
                api_key_required=False,
                description="FDA Adverse Event Reporting System",
                data_type="adverse_events"
            ),

            'fda_drugs': DataSource(
                name="FDA Drug Database",
                url="https://api.fda.gov/drug/label.json",
                api_key_required=False,
                description="FDA drug labeling information",
                data_type="drugs"
            ),

            # GitHub Medical Datasets
            'github_medical': DataSource(
                name="GitHub Medical Data",
                url="https://api.github.com/repos/medical-data/datasets",
                api_key_required=True,
                api_key_env="GITHUB_TOKEN",
                description="Open source medical datasets",
                data_type="medical"
            ),

            # OpenFDA Alternative
            'openfda': DataSource(
                name="OpenFDA",
                url="https://api.fda.gov/drug/event.json",
                api_key_required=False,
                description="OpenFDA drug event data",
                data_type="drug_events"
            )
        }

        return sources

    def acquire_all_data(self) -> Dict[str, bool]:
        """Acquire data from all available sources - ONLY REAL DATA"""
        results = {}

        logger.info("Starting REAL data acquisition from all sources...")

        # NHS Data (publicly available)
        results['nhs_prescriptions'] = self._acquire_nhs_prescriptions()
        results['nhs_drugs'] = self._acquire_nhs_drugs()

        # FDA Data (publicly available)
        results['fda_faers'] = self._acquire_fda_faers()
        results['fda_drugs'] = self._acquire_fda_drugs()

        # OpenFDA Data (publicly available)
        results['openfda'] = self._acquire_openfda()

        # Kaggle Data (requires API key)
        if self.api_keys['kaggle']:
            results['kaggle_drug_interactions'] = self._acquire_kaggle_drug_interactions()
            results['kaggle_diseases'] = self._acquire_kaggle_diseases()
            results['kaggle_prescriptions'] = self._acquire_kaggle_prescriptions()
        else:
            logger.warning("Kaggle API key not provided - skipping Kaggle datasets")
            results['kaggle_drug_interactions'] = False
            results['kaggle_diseases'] = False
            results['kaggle_prescriptions'] = False

        # GitHub Data (requires API key)
        if self.api_keys['github']:
            results['github_medical'] = self._acquire_github_medical()
        else:
            logger.warning("GitHub token not provided - skipping GitHub datasets")
            results['github_medical'] = False

        # Summary
        successful = sum(1 for success in results.values() if success)
        total = len(results)

        logger.info(f"Real data acquisition completed: {successful}/{total} sources successful")

        return results

    def _acquire_nhs_prescriptions(self) -> bool:
        """Acquire NHS prescription data - REAL DATA ONLY using NHS Open Data Portal API"""
        try:
            logger.info("Acquiring NHS prescription data from NHS Open Data Portal...")

            # NHS Business Services Authority Open Data Portal API
            base_url = "https://opendata.nhsbsa.net/api/3/action"

            # First, get list of available datasets
            try:
                # Get package list
                package_list_url = f"{base_url}/package_list"
                response = requests.get(package_list_url, timeout=30)

                if response.status_code != 200:
                    logger.error(f"NHS Open Data Portal not accessible: {response.status_code}")
                    return False

                packages = response.json()
                if 'result' not in packages:
                    logger.error("No packages found in NHS Open Data Portal")
                    return False

                # Look for prescription-related packages
                prescription_packages = []
                for package in packages['result']:
                    if any(keyword in package.lower() for keyword in ['prescription', 'prescribing', 'medicines']):
                        prescription_packages.append(package)

                if not prescription_packages:
                    logger.warning("No prescription packages found in NHS Open Data Portal")
                    return False

                logger.info(f"Found {len(prescription_packages)} prescription packages: {prescription_packages}")

                # Get data from the first prescription package
                package_name = prescription_packages[0]
                package_show_url = f"{base_url}/package_show?id={package_name}"
                response = requests.get(package_show_url, timeout=30)

                if response.status_code != 200:
                    logger.error(f"Could not get package details for {package_name}")
                    return False

                package_data = response.json()
                if 'result' not in package_data or 'resources' not in package_data['result']:
                    logger.error(f"No resources found in package {package_name}")
                    return False

                # Get the first CSV resource
                resources = package_data['result']['resources']
                csv_resource = None
                for resource in resources:
                    if resource.get('format', '').lower() == 'csv':
                        csv_resource = resource
                        break

                if not csv_resource:
                    logger.warning(f"No CSV resource found in package {package_name}")
                    return False

                # Download the CSV data
                csv_url = csv_resource['url']
                logger.info(f"Downloading NHS prescription data from: {csv_url}")

                response = requests.get(csv_url, timeout=60)
                if response.status_code != 200:
                    logger.error(f"Could not download CSV data: {response.status_code}")
                    return False

                # Save the data
                df = pd.read_csv(io.StringIO(response.text))
                output_file = self.data_dir / "nhs_prescriptions.csv"
                df.to_csv(output_file, index=False)

                logger.info(f"NHS prescription data saved: {len(df)} records to {output_file}")
                logger.info(f"Columns: {list(df.columns)}")
                return True

            except Exception as e:
                logger.error(f"Error accessing NHS Open Data Portal: {str(e)}")
                return False

        except Exception as e:
            logger.error(f"Error acquiring NHS prescription data: {str(e)}")
            return False

    def _acquire_nhs_drugs(self) -> bool:
        """Acquire NHS drug database - REAL DATA ONLY using NHS DMD"""
        try:
            logger.info("Acquiring NHS drug database from NHS DMD...")

            # NHS Dictionary of Medicines and Devices (DMD)
            # The DMD is available via NHS Open Data Portal
            base_url = "https://opendata.nhsbsa.net/api/3/action"

            try:
                # Get package list to find DMD data
                package_list_url = f"{base_url}/package_list"
                response = requests.get(package_list_url, timeout=30)

                if response.status_code != 200:
                    logger.error(f"NHS Open Data Portal not accessible: {response.status_code}")
                    return False

                packages = response.json()
                if 'result' not in packages:
                    logger.error("No packages found in NHS Open Data Portal")
                    return False

                # Look for DMD-related packages
                dmd_packages = []
                for package in packages['result']:
                    if any(keyword in package.lower() for keyword in ['dmd', 'drug', 'medicine', 'dictionary']):
                        dmd_packages.append(package)

                if not dmd_packages:
                    logger.warning("No DMD packages found in NHS Open Data Portal")
                    return False

                logger.info(f"Found {len(dmd_packages)} DMD packages: {dmd_packages}")

                # Get data from the first DMD package
                package_name = dmd_packages[0]
                package_show_url = f"{base_url}/package_show?id={package_name}"
                response = requests.get(package_show_url, timeout=30)

                if response.status_code != 200:
                    logger.error(f"Could not get package details for {package_name}")
                    return False

                package_data = response.json()
                if 'result' not in package_data or 'resources' not in package_data['result']:
                    logger.error(f"No resources found in package {package_name}")
                    return False

                # Get the first CSV resource
                resources = package_data['result']['resources']
                csv_resource = None
                for resource in resources:
                    if resource.get('format', '').lower() == 'csv':
                        csv_resource = resource
                        break

                if not csv_resource:
                    logger.warning(f"No CSV resource found in package {package_name}")
                    return False

                # Download the CSV data
                csv_url = csv_resource['url']
                logger.info(f"Downloading NHS DMD data from: {csv_url}")

                response = requests.get(csv_url, timeout=60)
                if response.status_code != 200:
                    logger.error(f"Could not download CSV data: {response.status_code}")
                    return False

                # Save the data
                df = pd.read_csv(io.StringIO(response.text))
                output_file = self.data_dir / "nhs_drugs.csv"
                df.to_csv(output_file, index=False)

                logger.info(f"NHS DMD data saved: {len(df)} records to {output_file}")
                logger.info(f"Columns: {list(df.columns)}")
                return True

            except Exception as e:
                logger.error(f"Error accessing NHS DMD: {str(e)}")
                return False

        except Exception as e:
            logger.error(f"Error acquiring NHS drug database: {str(e)}")
            return False

    def _acquire_kaggle_drug_interactions(self) -> bool:
        """Acquire drug interaction data from Kaggle - REAL DATA ONLY"""
        try:
            logger.info("Acquiring Kaggle drug interaction data...")

            if not self.api_keys['kaggle']:
                logger.error("Kaggle API key not provided. Set KAGGLE_API_KEY environment variable.")
                return False

            # Use Kaggle API to download dataset
            try:
                import kaggle
                kaggle.api.authenticate()

                # Download drug interactions dataset
                kaggle.api.dataset_download_files(
                    'jessicali9530/kuc-hackathon-winter-2018',
                    path=str(self.data_dir),
                    unzip=True
                )

                # Look for the downloaded file
                for file_path in self.data_dir.glob("*.csv"):
                    if "drug" in file_path.name.lower() or "interaction" in file_path.name.lower():
                        df = pd.read_csv(file_path)
                        output_file = self.data_dir / "kaggle_drug_interactions.csv"
                        df.to_csv(output_file, index=False)
                        logger.info(f"Kaggle drug interaction data saved: {len(df)} records to {output_file}")
                        return True

                logger.warning("Drug interactions dataset not found in downloaded files")
                return False

            except ImportError:
                logger.error("Kaggle package not installed. Run: pip install kaggle")
                return False
            except Exception as e:
                logger.error(f"Error downloading Kaggle dataset: {str(e)}")
                return False

        except Exception as e:
            logger.error(f"Error acquiring Kaggle drug interaction data: {str(e)}")
            return False

    def _acquire_kaggle_diseases(self) -> bool:
        """Acquire disease and symptoms data from Kaggle - REAL DATA ONLY"""
        try:
            logger.info("Acquiring Kaggle disease and symptoms data...")

            if not self.api_keys['kaggle']:
                logger.error("Kaggle API key not provided. Set KAGGLE_API_KEY environment variable.")
                return False

            try:
                import kaggle
                kaggle.api.authenticate()

                # Download disease symptoms dataset
                kaggle.api.dataset_download_files(
                    'itachi9604/disease-symptom-description-dataset',
                    path=str(self.data_dir),
                    unzip=True
                )

                # Look for the downloaded file
                for file_path in self.data_dir.glob("*.csv"):
                    if "disease" in file_path.name.lower() or "symptom" in file_path.name.lower():
                        df = pd.read_csv(file_path)
                        output_file = self.data_dir / "kaggle_diseases.csv"
                        df.to_csv(output_file, index=False)
                        logger.info(f"Kaggle disease data saved: {len(df)} records to {output_file}")
                        return True

                logger.warning("Disease symptoms dataset not found in downloaded files")
                return False

            except ImportError:
                logger.error("Kaggle package not installed. Run: pip install kaggle")
                return False
            except Exception as e:
                logger.error(f"Error downloading Kaggle dataset: {str(e)}")
                return False

        except Exception as e:
            logger.error(f"Error acquiring Kaggle disease data: {str(e)}")
            return False

    def _acquire_kaggle_prescriptions(self) -> bool:
        """Acquire prescription patterns data from Kaggle - REAL DATA ONLY"""
        try:
            logger.info("Acquiring Kaggle prescription patterns data...")

            if not self.api_keys['kaggle']:
                logger.error("Kaggle API key not provided. Set KAGGLE_API_KEY environment variable.")
                return False

            try:
                import kaggle
                kaggle.api.authenticate()

                # Download prescription patterns dataset
                kaggle.api.dataset_download_files(
                    'johnsmith88/heart-disease-dataset',
                    path=str(self.data_dir),
                    unzip=True
                )

                # Look for the downloaded file
                for file_path in self.data_dir.glob("*.csv"):
                    if "prescription" in file_path.name.lower() or "medical" in file_path.name.lower():
                        df = pd.read_csv(file_path)
                        output_file = self.data_dir / "kaggle_prescriptions.csv"
                        df.to_csv(output_file, index=False)
                        logger.info(f"Kaggle prescription data saved: {len(df)} records to {output_file}")
                        return True

                logger.warning("Prescription patterns dataset not found in downloaded files")
                return False

            except ImportError:
                logger.error("Kaggle package not installed. Run: pip install kaggle")
                return False
            except Exception as e:
                logger.error(f"Error downloading Kaggle dataset: {str(e)}")
                return False

        except Exception as e:
            logger.error(f"Error acquiring Kaggle prescription data: {str(e)}")
            return False

    def _acquire_fda_faers(self) -> bool:
        """Acquire FDA FAERS adverse event data - REAL DATA ONLY"""
        try:
            logger.info("Acquiring FDA FAERS adverse event data...")

            # FDA FAERS API
            url = "https://api.fda.gov/drug/event.json"

            try:
                # Get recent adverse events
                params = {
                    'limit': 1000,
                    'skip': 0
                }

                response = requests.get(url, params=params, timeout=30)
                if response.status_code == 200:
                    data = response.json()
                    if 'results' in data:
                        records = data['results']
                        df = pd.DataFrame(records)
                        output_file = self.data_dir / "fda_faers.csv"
                        df.to_csv(output_file, index=False)
                        logger.info(f"FDA FAERS data saved: {len(df)} records to {output_file}")
                        return True
                    else:
                        logger.warning("No FDA FAERS data found in response")
                        return False
                else:
                    logger.error(f"FDA FAERS API error: {response.status_code}")
                    return False

            except Exception as e:
                logger.error(f"Error accessing FDA FAERS API: {str(e)}")
                return False

        except Exception as e:
            logger.error(f"Error acquiring FDA FAERS data: {str(e)}")
            return False

    def _acquire_fda_drugs(self) -> bool:
        """Acquire FDA drug database - REAL DATA ONLY"""
        try:
            logger.info("Acquiring FDA drug database...")

            # FDA Drug Label API
            url = "https://api.fda.gov/drug/label.json"

            try:
                # Get drug labels
                params = {
                    'limit': 1000,
                    'skip': 0
                }

                response = requests.get(url, params=params, timeout=30)
                if response.status_code == 200:
                    data = response.json()
                    if 'results' in data:
                        records = data['results']
                        df = pd.DataFrame(records)
                        output_file = self.data_dir / "fda_drugs.csv"
                        df.to_csv(output_file, index=False)
                        logger.info(f"FDA drug database saved: {len(df)} records to {output_file}")
                        return True
                    else:
                        logger.warning("No FDA drug data found in response")
                        return False
                else:
                    logger.error(f"FDA Drug API error: {response.status_code}")
                    return False

            except Exception as e:
                logger.error(f"Error accessing FDA Drug API: {str(e)}")
                return False

        except Exception as e:
            logger.error(f"Error acquiring FDA drug database: {str(e)}")
            return False

    def _acquire_github_medical(self) -> bool:
        """Acquire medical data from GitHub repositories - REAL DATA ONLY"""
        try:
            logger.info("Acquiring GitHub medical data...")

            if not self.api_keys['github']:
                logger.error("GitHub token not provided. Set GITHUB_TOKEN environment variable.")
                return False

            # GitHub API
            url = "https://api.github.com/search/repositories"

            try:
                headers = {
                    'Authorization': f'token {self.api_keys["github"]}',
                    'Accept': 'application/vnd.github.v3+json'
                }

                # Search for medical datasets
                params = {
                    'q': 'medical dataset language:python',
                    'sort': 'stars',
                    'order': 'desc',
                    'per_page': 100
                }

                response = requests.get(url, headers=headers, params=params, timeout=30)
                if response.status_code == 200:
                    data = response.json()
                    if 'items' in data:
                        repositories = data['items']
                        df = pd.DataFrame(repositories)
                        output_file = self.data_dir / "github_medical.csv"
                        df.to_csv(output_file, index=False)
                        logger.info(f"GitHub medical data saved: {len(df)} records to {output_file}")
                        return True
                    else:
                        logger.warning("No GitHub medical repositories found")
                        return False
                else:
                    logger.error(f"GitHub API error: {response.status_code}")
                    return False

            except Exception as e:
                logger.error(f"Error accessing GitHub API: {str(e)}")
                return False

        except Exception as e:
            logger.error(f"Error acquiring GitHub medical data: {str(e)}")
            return False

    def _acquire_openfda(self) -> bool:
        """Acquire OpenFDA data - REAL DATA ONLY"""
        try:
            logger.info("Acquiring OpenFDA data...")

            # OpenFDA API
            url = "https://api.fda.gov/drug/event.json"

            try:
                # Get drug events
                params = {
                    'limit': 1000,
                    'skip': 0
                }

                response = requests.get(url, params=params, timeout=30)
                if response.status_code == 200:
                    data = response.json()
                    if 'results' in data:
                        records = data['results']
                        df = pd.DataFrame(records)
                        output_file = self.data_dir / "openfda.csv"
                        df.to_csv(output_file, index=False)
                        logger.info(f"OpenFDA data saved: {len(df)} records to {output_file}")
                        return True
                    else:
                        logger.warning("No OpenFDA data found in response")
                        return False
                else:
                    logger.error(f"OpenFDA API error: {response.status_code}")
                    return False

            except Exception as e:
                logger.error(f"Error accessing OpenFDA API: {str(e)}")
                return False

        except Exception as e:
            logger.error(f"Error acquiring OpenFDA data: {str(e)}")
            return False

    def get_data_summary(self) -> Dict[str, any]:
        """Get summary of acquired real data"""
        summary = {
            'total_sources': len(self.data_sources),
            'data_directory': str(self.data_dir),
            'files': [],
            'total_records': 0,
            'acquisition_date': datetime.now().isoformat(),
            'data_type': 'REAL_WORLD_DATA_ONLY'
        }

        # Check for data files
        for file_path in self.data_dir.glob("*.csv"):
            try:
                df = pd.read_csv(file_path)
                file_info = {
                    'filename': file_path.name,
                    'records': len(df),
                    'columns': list(df.columns),
                    'size_mb': round(file_path.stat().st_size / (1024 * 1024), 2)
                }
                summary['files'].append(file_info)
                summary['total_records'] += len(df)
            except Exception as e:
                logger.error(f"Error reading {file_path}: {str(e)}")

        return summary

    def create_database(self) -> bool:
        """Create SQLite database from acquired real data"""
        try:
            logger.info("Creating SQLite database from acquired real data...")

            db_path = self.data_dir / "pharmacy_dss.db"
            conn = sqlite3.connect(db_path)

            # Create tables and load data
            for file_path in self.data_dir.glob("*.csv"):
                table_name = file_path.stem
                df = pd.read_csv(file_path)

                # Clean column names for SQLite
                df.columns = [col.replace(' ', '_').replace('-', '_').lower() for col in df.columns]

                # Save to database
                df.to_sql(table_name, conn, if_exists='replace', index=False)
                logger.info(f"Loaded {len(df)} records into table '{table_name}'")

            conn.close()

            logger.info(f"Database created successfully: {db_path}")
            return True

        except Exception as e:
            logger.error(f"Error creating database: {str(e)}")
            return False

if __name__ == "__main__":
    # Set up logging
    logging.basicConfig(level=logging.INFO)

    # Initialize data acquisition
    data_acquisition = RealDataAcquisition()

    # Acquire all data
    results = data_acquisition.acquire_all_data()

    # Print results
    print("\n" + "="*50)
    print("REAL DATA ACQUISITION RESULTS")
    print("="*50)

    for source, success in results.items():
        status = "✅ SUCCESS" if success else "❌ FAILED"
        print(f"{source}: {status}")

    # Get summary
    summary = data_acquisition.get_data_summary()
    print(f"\nTotal records acquired: {summary['total_records']:,}")
    print(f"Data directory: {summary['data_directory']}")
    print(f"Data type: {summary['data_type']}")

    # Create database
    if data_acquisition.create_database():
        print("✅ Database created successfully")
    else:
        print("❌ Database creation failed")