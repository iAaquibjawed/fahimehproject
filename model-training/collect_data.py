"""
Medical Data Collection Pipeline
Collects real medical data from NHS Open Data Portal and FDA FAERS API
Target: 300K+ medical records
"""

import requests
import pandas as pd
import json
import time
from datetime import datetime
import os
from typing import Dict, List, Tuple

class MedicalDataCollector:
    def __init__(self):
        self.nhs_base_url = "https://opendata.nhsbsa.net/api/3/action"
        self.fda_base_url = "https://api.fda.gov/drug/event.json"
        self.data_dir = "medical_data"
        os.makedirs(self.data_dir, exist_ok=True)

    def collect_fda_faers_data(self, limit_per_request: int = 1000, total_records: int = 200000) -> pd.DataFrame:
        """
        Collect FDA FAERS adverse event data
        Target: 200K+ records
        """
        print("=" * 60)
        print("COLLECTING FDA FAERS DATA")
        print("=" * 60)

        all_records = []
        skip = 0
        total_collected = 0

        # FDA FAERS search parameters - various drug categories and conditions
        search_terms = [
            "patient.drug.openfda.pharm_class_epc:*",
            "patient.reaction.reactionmeddrapt:*",
            "serious:1",
            "serious:2",
            "receivedate:[20200101+TO+20241231]"
        ]

        for search_term in search_terms:
            if total_collected >= total_records:
                break

            print(f"\nSearching with: {search_term}")
            skip = 0

            while total_collected < total_records:
                try:
                    # FDA API query
                    url = f"{self.fda_base_url}?search={search_term}&limit={limit_per_request}&skip={skip}"
                    response = requests.get(url, timeout=30)

                    if response.status_code == 200:
                        data = response.json()

                        if 'results' not in data or len(data['results']) == 0:
                            print(f"No more results for this search term")
                            break

                        # Process each adverse event record
                        for record in data['results']:
                            try:
                                patient = record.get('patient', {})
                                drugs = patient.get('drug', [])
                                reactions = patient.get('reaction', [])

                                # Extract primary drug information
                                primary_drug = drugs[0] if drugs else {}
                                drug_name = primary_drug.get('medicinalproduct', 'Unknown')

                                # Extract reaction information
                                primary_reaction = reactions[0] if reactions else {}
                                reaction = primary_reaction.get('reactionmeddrapt', 'Unknown')

                                # Build flat record
                                flat_record = {
                                    'source': 'FDA_FAERS',
                                    'record_id': record.get('safetyreportid', ''),
                                    'receive_date': record.get('receivedate', ''),
                                    'serious': record.get('serious', 0),
                                    'patient_age': patient.get('patientonsetage', None),
                                    'patient_sex': patient.get('patientsex', None),
                                    'drug_name': drug_name,
                                    'drug_indication': primary_drug.get('drugindication', 'Unknown'),
                                    'reaction': reaction,
                                    'outcome': record.get('primarysource', {}).get('reportercountry', 'Unknown'),
                                    'num_drugs': len(drugs),
                                    'num_reactions': len(reactions)
                                }

                                all_records.append(flat_record)
                                total_collected += 1

                            except Exception as e:
                                continue

                        print(f"Collected {total_collected} records so far...")
                        skip += limit_per_request
                        time.sleep(0.5)  # Rate limiting

                    elif response.status_code == 404:
                        print(f"No more data available for this search")
                        break
                    else:
                        print(f"Error: Status {response.status_code}")
                        time.sleep(2)
                        break

                except Exception as e:
                    print(f"Error collecting data: {str(e)}")
                    time.sleep(2)
                    break

        df = pd.DataFrame(all_records)
        print(f"\nTotal FDA FAERS records collected: {len(df)}")
        return df

    def collect_nhs_prescription_data(self, target_records: int = 100000) -> pd.DataFrame:
        """
        Collect NHS prescription data
        Target: 100K+ records
        """
        print("\n" + "=" * 60)
        print("COLLECTING NHS PRESCRIPTION DATA")
        print("=" * 60)

        all_records = []

        try:
            # Get list of available datasets
            package_list_url = f"{self.nhs_base_url}/package_list"
            response = requests.get(package_list_url, timeout=30)

            if response.status_code == 200:
                packages = response.json()
                print(f"Found {len(packages['result'])} datasets")

                # Focus on prescription and drug datasets
                relevant_keywords = ['prescription', 'drug', 'medication', 'dispensing', 'pharmacy']

                for package_name in packages['result'][:20]:  # Check first 20 packages
                    if any(keyword in package_name.lower() for keyword in relevant_keywords):
                        print(f"\nFetching dataset: {package_name}")

                        try:
                            # Get package details
                            package_url = f"{self.nhs_base_url}/package_show?id={package_name}"
                            pkg_response = requests.get(package_url, timeout=30)

                            if pkg_response.status_code == 200:
                                pkg_data = pkg_response.json()
                                resources = pkg_data['result'].get('resources', [])

                                # Download CSV resources
                                for resource in resources:
                                    if resource.get('format', '').upper() == 'CSV':
                                        csv_url = resource.get('url')
                                        print(f"Downloading: {resource.get('name', 'Unknown')}")

                                        try:
                                            df_temp = pd.read_csv(csv_url, nrows=50000)  # Limit rows per file

                                            # Add metadata
                                            df_temp['source'] = 'NHS_OpenData'
                                            df_temp['dataset'] = package_name
                                            df_temp['collection_date'] = datetime.now().strftime('%Y-%m-%d')

                                            all_records.append(df_temp)
                                            print(f"Added {len(df_temp)} records")

                                            if sum(len(df) for df in all_records) >= target_records:
                                                break

                                        except Exception as e:
                                            print(f"Error downloading CSV: {str(e)}")
                                            continue

                                if sum(len(df) for df in all_records) >= target_records:
                                    break

                        except Exception as e:
                            print(f"Error processing package: {str(e)}")
                            continue

                        time.sleep(1)  # Rate limiting

        except Exception as e:
            print(f"Error accessing NHS API: {str(e)}")

        if all_records:
            df = pd.concat(all_records, ignore_index=True)
            print(f"\nTotal NHS records collected: {len(df)}")
            return df
        else:
            print("No NHS data collected")
            return pd.DataFrame()

    def save_data(self, fda_df: pd.DataFrame, nhs_df: pd.DataFrame):
        """Save collected data to CSV files"""
        print("\n" + "=" * 60)
        print("SAVING DATA TO CSV FILES")
        print("=" * 60)

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

        # Save FDA data
        fda_file = f"{self.data_dir}/fda_faers_data_{timestamp}.csv"
        fda_df.to_csv(fda_file, index=False)
        print(f"✓ Saved FDA data: {fda_file} ({len(fda_df)} records)")

        # Save NHS data
        if not nhs_df.empty:
            nhs_file = f"{self.data_dir}/nhs_prescription_data_{timestamp}.csv"
            nhs_df.to_csv(nhs_file, index=False)
            print(f"✓ Saved NHS data: {nhs_file} ({len(nhs_df)} records)")

        print(f"\n{'=' * 60}")
        print(f"TOTAL RECORDS COLLECTED: {len(fda_df) + len(nhs_df)}")
        print(f"{'=' * 60}")

def main():
    """Main execution function"""
    collector = MedicalDataCollector()

    print("\n" + "=" * 60)
    print("MEDICAL DATA COLLECTION PIPELINE")
    print("Target: 300K+ real medical records")
    print("=" * 60)

    start_time = time.time()

    # Collect FDA FAERS data (200K records)
    fda_df = collector.collect_fda_faers_data(limit_per_request=1000, total_records=200000)

    # Collect NHS prescription data (100K records)
    nhs_df = collector.collect_nhs_prescription_data(target_records=100000)

    # Save all data
    collector.save_data(fda_df, nhs_df)

    elapsed_time = time.time() - start_time
    print(f"\n✓ Data collection completed in {elapsed_time/60:.2f} minutes")
    print(f"✓ Files saved in '{collector.data_dir}/' directory")

if __name__ == "__main__":
    main()