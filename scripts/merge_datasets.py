#!/usr/bin/env python3
"""
Merge & Clean Script for CS2 Anti-Cheat Dataset
================================================
1. Cleans the new cheaters dataset (removes players with no stats)
2. Merges with existing clean dataset
3. Removes duplicates (keeps the cheater label if duplicate exists)

Usage:
    python merge_datasets.py
"""

import pandas as pd
import numpy as np

# ============================================================================
# CONFIGURATION
# ============================================================================

# Input files
NEW_CHEATERS_FILE = "enriched_cheaters.csv"      # New cheaters from collection
EXISTING_DATASET_FILE = "cs2_clean_dataset.csv"  # Your existing clean dataset

# Output file
OUTPUT_FILE = "merged_dataset.csv"

# Cleaning thresholds (same as your original clean_dataset.py)
MIN_KILLS = 100
MIN_ROUNDS = 50


def clean_cheaters(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the cheaters dataset - remove players with no/insufficient stats."""
    
    print(f"\n{'='*60}")
    print("CLEANING NEW CHEATERS")
    print(f"{'='*60}")
    
    initial_count = len(df)
    print(f"Initial players: {initial_count}")
    
    # Filter: must be CONFIRMED VAC banned (vac_banned == 1)
    # Some players in our collected list no longer show as banned
    df = df[df['vac_banned'] == 1]
    print(f"After confirmed VAC ban filter: {len(df)}")
    
    # Filter: must have minimum kills
    df = df[df['total_kills'] >= MIN_KILLS]
    print(f"After min {MIN_KILLS} kills filter: {len(df)}")
    
    # Filter: must have minimum rounds
    df = df[df['total_rounds_played'] >= MIN_ROUNDS]
    print(f"After min {MIN_ROUNDS} rounds filter: {len(df)}")
    
    # Remove any with 0 in key stats (indicates no data)
    key_columns = ['total_kills', 'total_deaths', 'total_rounds_played']
    for col in key_columns:
        if col in df.columns:
            df = df[df[col] > 0]
    
    print(f"Final cleaned cheaters: {len(df)}")
    print(f"Removed: {initial_count - len(df)} ({(initial_count - len(df))/initial_count*100:.1f}%)")
    
    return df


def merge_datasets(cheaters_df: pd.DataFrame, existing_df: pd.DataFrame) -> pd.DataFrame:
    """Merge datasets and handle duplicates."""
    
    print(f"\n{'='*60}")
    print("MERGING DATASETS")
    print(f"{'='*60}")
    
    print(f"New cheaters (cleaned): {len(cheaters_df)}")
    print(f"Existing dataset: {len(existing_df)}")
    print(f"  - Existing cheaters: {existing_df['vac_banned'].sum()}")
    print(f"  - Existing legitimate: {len(existing_df) - existing_df['vac_banned'].sum()}")
    
    # Ensure steam_id is string in both
    cheaters_df['steam_id'] = cheaters_df['steam_id'].astype(str)
    existing_df['steam_id'] = existing_df['steam_id'].astype(str)
    
    # Find duplicates (cheaters that already exist in the dataset)
    duplicate_ids = set(cheaters_df['steam_id']) & set(existing_df['steam_id'])
    print(f"\nDuplicate steam_ids found: {len(duplicate_ids)}")
    
    # Remove duplicates from new cheaters (they're already in existing)
    new_cheaters_only = cheaters_df[~cheaters_df['steam_id'].isin(duplicate_ids)]
    print(f"New unique cheaters to add: {len(new_cheaters_only)}")
    
    # For duplicates in existing dataset, ensure they're marked as cheaters
    # (in case they weren't detected as cheaters before)
    existing_df.loc[existing_df['steam_id'].isin(duplicate_ids), 'vac_banned'] = True
    
    # Get common columns (in case schemas differ slightly)
    common_cols = list(set(new_cheaters_only.columns) & set(existing_df.columns))
    print(f"Common columns: {len(common_cols)}")
    
    # Merge
    merged = pd.concat([
        existing_df[common_cols],
        new_cheaters_only[common_cols]
    ], ignore_index=True)
    
    # Final duplicate check (just in case)
    before_dedup = len(merged)
    merged = merged.drop_duplicates(subset=['steam_id'], keep='first')
    after_dedup = len(merged)
    
    if before_dedup != after_dedup:
        print(f"Removed {before_dedup - after_dedup} additional duplicates")
    
    return merged


def print_summary(df: pd.DataFrame):
    """Print final dataset summary."""
    
    print(f"\n{'='*60}")
    print("FINAL MERGED DATASET")
    print(f"{'='*60}")
    
    total = len(df)
    cheaters = int(df['vac_banned'].sum())
    legitimate = total - cheaters
    
    print(f"Total players:    {total}")
    print(f"Cheaters:         {cheaters} ({cheaters/total*100:.1f}%)")
    print(f"Legitimate:       {legitimate} ({legitimate/total*100:.1f}%)")
    print(f"Class ratio:      1:{legitimate/cheaters:.1f}" if cheaters > 0 else "No cheaters!")
    
    # Stats quality check
    if 'total_kills' in df.columns:
        has_stats = (df['total_kills'] > 0).sum()
        print(f"\nPlayers with game stats: {has_stats} ({has_stats/total*100:.1f}%)")
    
    # Key stats
    print(f"\n--- Cheater Stats ---")
    cheater_data = df[df['vac_banned'] == True]
    if len(cheater_data) > 0 and 'kill_death_ratio' in df.columns:
        print(f"Avg K/D:          {cheater_data['kill_death_ratio'].mean():.2f}")
        print(f"Avg Headshot %:   {cheater_data['headshot_ratio'].mean()*100:.1f}%")
        print(f"Avg Accuracy:     {cheater_data['total_accuracy'].mean()*100:.1f}%")
    
    print(f"\n--- Legitimate Stats ---")
    legit_data = df[df['vac_banned'] == False]
    if len(legit_data) > 0 and 'kill_death_ratio' in df.columns:
        print(f"Avg K/D:          {legit_data['kill_death_ratio'].mean():.2f}")
        print(f"Avg Headshot %:   {legit_data['headshot_ratio'].mean()*100:.1f}%")
        print(f"Avg Accuracy:     {legit_data['total_accuracy'].mean()*100:.1f}%")


def main():
    print("""
╔══════════════════════════════════════════════════════════════╗
║         CS2 Anti-Cheat Dataset Merge & Clean                 ║
╚══════════════════════════════════════════════════════════════╝
    """)
    
    # Load new cheaters
    print(f"Loading {NEW_CHEATERS_FILE}...")
    try:
        cheaters_df = pd.read_csv(NEW_CHEATERS_FILE)
        print(f"  Loaded {len(cheaters_df)} cheaters")
    except FileNotFoundError:
        print(f"ERROR: {NEW_CHEATERS_FILE} not found!")
        print("Run the enrichment script first.")
        return
    
    # Load existing dataset
    print(f"Loading {EXISTING_DATASET_FILE}...")
    try:
        existing_df = pd.read_csv(EXISTING_DATASET_FILE)
        print(f"  Loaded {len(existing_df)} players")
    except FileNotFoundError:
        print(f"ERROR: {EXISTING_DATASET_FILE} not found!")
        return
    
    # Clean cheaters
    cleaned_cheaters = clean_cheaters(cheaters_df)
    
    if len(cleaned_cheaters) == 0:
        print("\n⚠️ WARNING: No cheaters passed the cleaning filters!")
        print("Try lowering MIN_KILLS or MIN_ROUNDS thresholds.")
        return
    
    # Merge
    merged_df = merge_datasets(cleaned_cheaters, existing_df)
    
    # Save
    merged_df.to_csv(OUTPUT_FILE, index=False)
    print(f"\n✅ Saved to {OUTPUT_FILE}")
    
    # Summary
    print_summary(merged_df)
    
    print(f"""
{'='*60}
NEXT STEPS
{'='*60}
1. Run feature engineering:
   python engineer_features.py {OUTPUT_FILE} cs2_engineered_dataset.csv

2. Train the model:
   python train_model_v3.py
{'='*60}
    """)


if __name__ == "__main__":
    main()