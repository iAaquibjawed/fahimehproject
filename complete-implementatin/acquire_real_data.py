#!/usr/bin/env python3
"""
Real Data Acquisition Runner
Downloads and processes ONLY real medical data from multiple sources
NO synthetic data generation
"""

import sys
import os
import logging
from pathlib import Path

# Add backend directory to path
backend_path = Path(__file__).parent / "backend"
sys.path.insert(0, str(backend_path))

from real_data_acquisition import RealDataAcquisition

def main():
    """Main function to run real data acquisition"""

    # Set up logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('real_data_acquisition.log'),
            logging.StreamHandler()
        ]
    )

    logger = logging.getLogger(__name__)

    print("="*60)
    print("🏥 PHARMACY DSS - REAL DATA ACQUISITION ONLY")
    print("="*60)
    print("Downloading ONLY real medical data from:")
    print("• NHS (UK prescription data)")
    print("• Kaggle (medical datasets)")
    print("• FDA FAERS (adverse events)")
    print("• GitHub (open source medical data)")
    print("• OpenFDA (drug safety data)")
    print("="*60)
    print("⚠️  NO SYNTHETIC DATA GENERATION")
    print("⚠️  ONLY REAL-WORLD DATA SOURCES")
    print("="*60)

    try:
        # Initialize data acquisition
        data_acquisition = RealDataAcquisition()

        # Check for API keys
        api_keys = {
            'KAGGLE_API_KEY': os.getenv('KAGGLE_API_KEY'),
            'NHS_API_KEY': os.getenv('NHS_API_KEY'),
            'FDA_API_KEY': os.getenv('FDA_API_KEY'),
            'GITHUB_TOKEN': os.getenv('GITHUB_TOKEN')
        }

        print("\n🔑 API Keys Status:")
        for key, value in api_keys.items():
            status = "✅ Available" if value else "❌ Not set"
            print(f"  {key}: {status}")

        # Check if we have at least one API key
        available_keys = [k for k, v in api_keys.items() if v]
        if not available_keys:
            print("\n⚠️  WARNING: No API keys provided!")
            print("💡 You can still acquire some real data:")
            print("   • NHS data (publicly available)")
            print("   • FDA data (publicly available)")
            print("   • OpenFDA data (publicly available)")
            print("\n🔧 For additional data sources, set environment variables:")
            print("   export KAGGLE_API_KEY='your_key_here'")
            print("   export GITHUB_TOKEN='your_token_here'")
            print("\n🚀 Continuing with publicly available data sources...")

        print(f"\n📥 Starting real data acquisition...")
        print(f"✅ Using {len(available_keys)} API key(s)")

        # Acquire all data
        results = data_acquisition.acquire_all_data()

        # Print results
        print("\n" + "="*50)
        print("📊 REAL DATA ACQUISITION RESULTS")
        print("="*50)

        successful_sources = []
        failed_sources = []

        for source, success in results.items():
            if success:
                status = "✅ SUCCESS"
                successful_sources.append(source)
            else:
                status = "❌ FAILED"
                failed_sources.append(source)
            print(f"{source}: {status}")

        # Get summary
        summary = data_acquisition.get_data_summary()

        print(f"\n📈 SUMMARY:")
        print(f"  Total sources: {len(results)}")
        print(f"  Successful: {len(successful_sources)}")
        print(f"  Failed: {len(failed_sources)}")
        print(f"  Total records: {summary['total_records']:,}")
        print(f"  Data directory: {summary['data_directory']}")
        print(f"  Data type: {summary['data_type']}")

        # List acquired files
        if summary['files']:
            print(f"\n📁 ACQUIRED FILES:")
            for file_info in summary['files']:
                print(f"  {file_info['filename']}: {file_info['records']:,} records ({file_info['size_mb']} MB)")

        # Create database
        if summary['total_records'] > 0:
            print(f"\n🗄️  Creating SQLite database...")
            if data_acquisition.create_database():
                print("✅ Database created successfully")
            else:
                print("❌ Database creation failed")

        # Final status
        if len(successful_sources) > 0:
            print(f"\n🎉 SUCCESS! Acquired real data from {len(successful_sources)} sources")
            print(f"📊 Total records: {summary['total_records']:,}")
            print(f"📁 Data location: {summary['data_directory']}")
            print(f"🗄️  Database: {summary['data_directory']}/pharmacy_dss.db")

            print(f"\n🚀 Next steps:")
            print(f"  1. Review the acquired real data")
            print(f"  2. Run model training on real data")
            print(f"  3. Validate model performance")
            print(f"  4. Deploy to production")
        else:
            print(f"\n❌ No real data was successfully acquired")
            print(f"💡 Check API keys and network connectivity")
            print(f"🔧 Make sure you have set the required API keys:")
            print(f"   export KAGGLE_API_KEY='your_key_here'")
            print(f"   export GITHUB_TOKEN='your_token_here'")

    except Exception as e:
        logger.error(f"Error in main: {str(e)}")
        print(f"\n❌ Error: {str(e)}")
        return 1

    return 0

if __name__ == "__main__":
    exit(main())