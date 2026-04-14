# run in this way python Functions/extract_feature_metadata.py

"""
Feature Metadata Extraction - Using ACTUAL Preprocessing Pipeline
==================================================================
Extracts real feature names from trained datasets by loading them
through the same preprocessing pipeline used during training.

Location: Functions/extract_feature_metadata.py
"""

import sqlite3
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from datetime import datetime

# Add parent directory to path to enable imports
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(REPO_ROOT))

# Now import from Functions package
from Functions import preprocess

# ============================================================================
# PATHS
# ============================================================================
# REPO_ROOT already defined above during imports
DB_ROOT = REPO_ROOT / "databases"
DB_RESULTS_DIR = DB_ROOT / "results"

BENCHMARK_DB = DB_RESULTS_DIR / "benchmark_results.db"
DEPICT_EXPLAINABILITY_DB = DB_RESULTS_DIR / "depict_explainability.db"

# ============================================================================
# DATABASE FUNCTIONS
# ============================================================================

def create_feature_names_table(db_path):
    """Create simplified feature_names table with JSON column."""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # Create new simplified table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS feature_names (
            primary_use TEXT PRIMARY KEY,
            feature_names_json TEXT NOT NULL,
            option_number INTEGER,
            n_features INTEGER,
            data_source TEXT,
            timestamp TEXT
        )
    """)
    
    conn.commit()
    conn.close()
    print(f"✅ Created feature_names table")


def create_legacy_feature_metadata_table(db_path):
    """Create detailed feature_metadata table (legacy format, optional)."""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS feature_metadata (
            primary_use TEXT,
            option_number INTEGER,
            data_source TEXT,
            n_features INTEGER,
            feature_index INTEGER,
            feature_name TEXT,
            timestamp TEXT,
            PRIMARY KEY (primary_use, option_number, feature_index)
        )
    """)
    
    conn.commit()
    conn.close()
    print(f"✅ Created feature_metadata table (legacy detailed format)")


def get_trained_datasets():
    """Get all (primary_use, option_number) pairs from trained models."""
    conn = sqlite3.connect(BENCHMARK_DB)
    
    query = """
    SELECT DISTINCT primary_use, option_number
    FROM prediction_performance
    ORDER BY primary_use, option_number
    """
    
    df = pd.read_sql_query(query, conn)
    conn.close()
    
    return [(row['primary_use'], row['option_number']) for _, row in df.iterrows()]


def determine_data_source(primary_use):
    """Determine data source - same logic as benchmark_runner.py and depict_runner.py."""
    if primary_use == 'cofactor':
        return 'cofactor'
    elif primary_use == 'cofactor_daily':
        return 'cofactor_daily'
    elif primary_use == 'challenger':
        return 'challenger'
    elif primary_use == 'unicon':
        return 'unicon'
    elif primary_use == 'residential':
        return 'london_hydro'
    else:
        return 'bdg2'

# ============================================================================
# FEATURE EXTRACTION FROM CONTAINER
# ============================================================================

def extract_feature_names_from_container(container):
    """
    Extract feature names from the preprocessing container.
    Tries multiple strategies to find the actual feature names.
    
    Args:
        container: The container object returned by load_and_preprocess_data_with_sequences()
    
    Returns:
        list of str: Feature names, or None if extraction failed
    """
    feature_names = None
    extraction_method = None
    
    # Strategy 1: Check for feature_names attribute
    if hasattr(container, 'feature_names') and container.feature_names is not None:
        feature_names = list(container.feature_names)
        extraction_method = "container.feature_names"
    
    # Strategy 2: Check for column_names attribute
    elif hasattr(container, 'column_names') and container.column_names is not None:
        feature_names = list(container.column_names)
        extraction_method = "container.column_names"
    
    # Strategy 3: Check scaler feature names
    elif hasattr(container, 'scaler_X') and container.scaler_X is not None:
        if hasattr(container.scaler_X, 'feature_names_in_'):
            feature_names = list(container.scaler_X.feature_names_in_)
            extraction_method = "container.scaler_X.feature_names_in_"
    
    # Strategy 4: Check raw_data columns
    elif hasattr(container, 'raw_data') and container.raw_data is not None:
        if hasattr(container.raw_data, 'columns'):
            all_cols = list(container.raw_data.columns)
            # Exclude target column
            feature_names = [col for col in all_cols if col.lower() not in ['energy', 'target', 'y']]
            extraction_method = "container.raw_data.columns"
    
    # Strategy 5: Check X_train columns if it's a DataFrame
    elif hasattr(container, 'X_train') and hasattr(container.X_train, 'columns'):
        feature_names = list(container.X_train.columns)
        extraction_method = "container.X_train.columns"
    
    # Strategy 6: Try to get from original_features attribute
    elif hasattr(container, 'original_features') and container.original_features is not None:
        feature_names = list(container.original_features)
        extraction_method = "container.original_features"
    
    # Strategy 7: Last resort - generate generic names
    if feature_names is None:
        if hasattr(container, 'X_train'):
            if len(container.X_train.shape) == 3:
                n_features = container.X_train.shape[2]
            elif len(container.X_train.shape) == 2:
                n_features = container.X_train.shape[1]
            else:
                n_features = 0
            
            if n_features > 0:
                feature_names = [f"Feature_{i}" for i in range(n_features)]
                extraction_method = "generic (from X_train.shape)"
                print(f"    ⚠️  Using generic feature names")
    
    if feature_names is not None:
        print(f"    ✓ Extracted via: {extraction_method}")
        print(f"      Features: {', '.join(feature_names[:5])}{'...' if len(feature_names) > 5 else ''}")
    
    return feature_names


def load_and_extract_features(primary_use, option_number, data_source):
    """
    Load dataset using actual preprocessing pipeline and extract feature names.
    
    Args:
        primary_use: Dataset name
        option_number: Dataset option number
        data_source: Data source identifier
    
    Returns:
        dict with 'feature_names', 'n_features', 'data_source', or None if failed
    """
    print(f"\n  📊 {primary_use} (option {option_number}, source: {data_source})")
    
    try:
        # Use EXACT same function as benchmark_runner.py and depict_runner.py
        container = preprocess.load_and_preprocess_data_with_sequences(
            None,  # db_path auto-selected based on data_source
            primary_use,
            option_number,
            scaled=True,
            scale_type="both",
            data_source=data_source
        )
        
        # Extract feature names
        feature_names = extract_feature_names_from_container(container)
        
        if feature_names is None:
            print(f"    ❌ Could not extract feature names")
            return None
        
        # Verify against actual data shape
        if hasattr(container, 'X_train'):
            if len(container.X_train.shape) == 3:
                actual_n_features = container.X_train.shape[2]
            elif len(container.X_train.shape) == 2:
                actual_n_features = container.X_train.shape[1]
            else:
                actual_n_features = len(feature_names)
        else:
            actual_n_features = len(feature_names)
        
        # Adjust feature names if count doesn't match
        if len(feature_names) != actual_n_features:
            print(f"    ⚠️  Mismatch: {len(feature_names)} names vs {actual_n_features} actual features")
            
            if len(feature_names) > actual_n_features:
                feature_names = feature_names[:actual_n_features]
                print(f"       Truncated to {actual_n_features} features")
            else:
                for i in range(len(feature_names), actual_n_features):
                    feature_names.append(f"Feature_{i}")
                print(f"       Padded to {actual_n_features} features")
        
        print(f"    ✅ Extracted {len(feature_names)} features")
        
        return {
            'feature_names': feature_names,
            'n_features': len(feature_names),
            'data_source': data_source,
            'option_number': option_number
        }
        
    except Exception as e:
        print(f"    ❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return None


def save_feature_names_json(db_path, primary_use, feature_info):
    """
    Save feature names to the new simplified feature_names table.
    Stores all feature names as JSON in a single row.
    """
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # Convert feature names to JSON
    feature_names_json = json.dumps(feature_info['feature_names'])
    
    cursor.execute("""
        INSERT OR REPLACE INTO feature_names
        (primary_use, feature_names_json, option_number, n_features, data_source, timestamp)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (
        primary_use,
        feature_names_json,
        feature_info['option_number'],
        feature_info['n_features'],
        feature_info['data_source'],
        datetime.now().isoformat()
    ))
    
    conn.commit()
    conn.close()
    print(f"    💾 Saved to feature_names table (JSON format)")


def save_feature_metadata_detailed(db_path, primary_use, option_number, feature_info):
    """
    Save to legacy detailed format (optional, for backward compatibility).
    One row per feature with individual feature_index and feature_name.
    """
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    for idx, feature_name in enumerate(feature_info['feature_names']):
        cursor.execute("""
            INSERT OR REPLACE INTO feature_metadata
            (primary_use, option_number, data_source, n_features, 
             feature_index, feature_name, timestamp)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            primary_use,
            option_number,
            feature_info['data_source'],
            feature_info['n_features'],
            idx,
            str(feature_name),
            datetime.now().isoformat()
        ))
    
    conn.commit()
    conn.close()
    print(f"    💾 Saved to feature_metadata table (detailed format)")


def get_feature_names_for_primary_use(db_path, primary_use):
    """
    Retrieve feature names from database for a given primary_use.
    
    Args:
        db_path: Path to database
        primary_use: Primary use category
    
    Returns:
        list of str: Feature names, or None if not found
    """
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    cursor.execute("""
        SELECT feature_names_json 
        FROM feature_names 
        WHERE primary_use = ?
    """, (primary_use,))
    
    result = cursor.fetchone()
    conn.close()
    
    if result:
        return json.loads(result[0])
    return None


def verify_feature_names(db_path):
    """Verify extracted feature names in both tables."""
    conn = sqlite3.connect(db_path)
    
    print("\n" + "="*80)
    print("📊 VERIFICATION")
    print("="*80)
    
    # Check new simplified table
    print("\n🔍 feature_names table (JSON format):")
    df_json = pd.read_sql_query("""
        SELECT primary_use, option_number, n_features, data_source
        FROM feature_names
        ORDER BY primary_use
    """, conn)
    
    if not df_json.empty:
        for _, row in df_json.iterrows():
            print(f"  • {row['primary_use']} (opt {row['option_number']}): "
                  f"{row['n_features']} features [{row['data_source']}]")
    else:
        print("  (empty)")
    
    # Show sample feature names from JSON
    print("\n📋 Sample Feature Names from JSON:")
    cursor = conn.cursor()
    cursor.execute("""
        SELECT primary_use, feature_names_json
        FROM feature_names
        ORDER BY primary_use
        LIMIT 3
    """)
    
    for primary_use, json_data in cursor.fetchall():
        feature_names = json.loads(json_data)
        print(f"\n  {primary_use.upper()}:")
        for i, name in enumerate(feature_names[:10]):
            print(f"    [{i}] {name}")
        if len(feature_names) > 10:
            print(f"    ... and {len(feature_names) - 10} more")
    
    # Check legacy detailed table if it exists
    cursor.execute("""
        SELECT name FROM sqlite_master 
        WHERE type='table' AND name='feature_metadata'
    """)
    
    if cursor.fetchone():
        print("\n🔍 feature_metadata table (detailed format):")
        df_detailed = pd.read_sql_query("""
            SELECT primary_use, option_number, COUNT(*) as n_features
            FROM feature_metadata
            GROUP BY primary_use, option_number
            ORDER BY primary_use
        """, conn)
        
        if not df_detailed.empty:
            for _, row in df_detailed.iterrows():
                print(f"  • {row['primary_use']} (opt {row['option_number']}): "
                      f"{row['n_features']} features")
        else:
            print("  (empty)")
    
    conn.close()
    print("\n" + "="*80)


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main(save_both_formats=True):
    """
    Main extraction function.
    
    Args:
        save_both_formats: If True, saves to both new JSON table and legacy detailed table.
                          If False, only saves to new JSON table.
    
    Usage:
        # From repo root:
        python Functions/extract_feature_metadata.py
        
        # From Functions directory:
        python extract_feature_metadata.py
    """
    print("="*80)
    print("🔬 FEATURE METADATA EXTRACTION")
    print("="*80)
    print("Using ACTUAL preprocessing pipeline to extract real feature names")
    print("="*80)
    
    # Create tables
    print("\n1️⃣  Creating tables...")
    create_feature_names_table(DEPICT_EXPLAINABILITY_DB)
    
    if save_both_formats:
        create_legacy_feature_metadata_table(DEPICT_EXPLAINABILITY_DB)
        print("   📝 Saving to BOTH formats (new JSON + legacy detailed)")
    else:
        print("   📝 Saving to new JSON format ONLY")
    
    # Get trained datasets
    print("\n2️⃣  Finding trained datasets...")
    datasets = get_trained_datasets()
    print(f"   Found {len(datasets)} datasets")
    
    if not datasets:
        print("\n   ❌ No trained datasets found!")
        print("   Run benchmark_runner.py or depict_runner.py first")
        return
    
    # Extract features
    print("\n3️⃣  Extracting features from actual data...")
    
    success = 0
    failed = 0
    
    for primary_use, option_number in datasets:
        data_source = determine_data_source(primary_use)
        feature_info = load_and_extract_features(primary_use, option_number, data_source)
        
        if feature_info:
            # Save to new JSON table (primary)
            save_feature_names_json(DEPICT_EXPLAINABILITY_DB, primary_use, feature_info)
            
            # Save to legacy detailed table (optional)
            if save_both_formats:
                save_feature_metadata_detailed(
                    DEPICT_EXPLAINABILITY_DB, 
                    primary_use, 
                    option_number, 
                    feature_info
                )
            
            success += 1
        else:
            failed += 1
    
    print(f"\n   ✅ Success: {success}")
    if failed > 0:
        print(f"   ❌ Failed: {failed}")
    
    # Verify
    print("\n4️⃣  Verifying...")
    verify_feature_names(DEPICT_EXPLAINABILITY_DB)
    
    print("\n✅ EXTRACTION COMPLETE!")
    print("\n💡 Usage Examples:")
    print("   # Get feature names for a primary_use:")
    print("   from extract_feature_metadata import get_feature_names_for_primary_use")
    print("   features = get_feature_names_for_primary_use(DEPICT_EXPLAINABILITY_DB, 'office')")
    print("   print(features)  # ['temperature', 'humidity', ...]")
    print("="*80)


if __name__ == "__main__":
    print("\n" + "="*80)
    print("🔬 FEATURE METADATA EXTRACTION")
    print("="*80)
    print(f"📂 Running from: {SCRIPT_DIR}")
    print(f"📂 Repo root: {REPO_ROOT}")
    print(f"💾 Database: {DEPICT_EXPLAINABILITY_DB}")
    print("="*80)
    
    print("\n⚠️  This script will load all trained datasets to extract feature names")
    response = input("Continue? (Y/n): ").strip().lower()
    
    if response != 'n':
        # Choose format
        print("\n📋 Save format:")
        print("  [1] New JSON format only (recommended)")
        print("  [2] Both JSON and legacy detailed format")
        
        format_choice = input("Select [1]: ").strip() or "1"
        save_both = (format_choice == "2")
        
        main(save_both_formats=save_both)
    else:
        print("Cancelled")