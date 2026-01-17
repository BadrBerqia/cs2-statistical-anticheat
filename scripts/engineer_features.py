#!/usr/bin/env python3
"""
Advanced Feature Engineering for CS2 Cheat Detection
=====================================================
Creates sophisticated features that help distinguish cheaters from legitimate players.

Key insight: Cheaters have UNUSUAL PATTERNS, not just high stats.
- Aimbots: unnaturally high headshot % relative to accuracy
- Wallhacks: high first-kill rate, unusual positioning stats
- New accounts: low hours but high skill
- Weapon anomalies: dominating with weapons they shouldn't be good at

This script adds 15+ engineered features designed to catch these patterns.
"""

import pandas as pd
import numpy as np
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add engineered features designed to detect cheating patterns.
    
    Args:
        df: DataFrame with raw Steam API statistics
        
    Returns:
        DataFrame with additional engineered features
    """
    df = df.copy()
    
    # ============================================================
    # CATEGORY 1: Skill vs Experience Anomalies
    # Cheaters often have high skill with low playtime
    # ============================================================
    
    # Hours played (convert minutes to hours)
    if 'total_playtime_cs2' in df.columns:
        df['hours_played'] = df['total_playtime_cs2'] / 60
    else:
        df['hours_played'] = 0
    
    # Skill per hour (K/D normalized by playtime)
    # High value = suspiciously skilled for time invested
    if 'kd_ratio' in df.columns and 'hours_played' in df.columns:
        df['skill_per_hour'] = df['kd_ratio'] / (df['hours_played'] + 1)
        df['skill_per_hour'] = df['skill_per_hour'].clip(0, 1)  # Normalize
    
    # Win rate per hour (how fast they're winning)
    if 'win_ratio' in df.columns and 'hours_played' in df.columns:
        df['winrate_per_hour'] = df['win_ratio'] / (df['hours_played'] + 1) * 100
        df['winrate_per_hour'] = df['winrate_per_hour'].clip(0, 1)
    
    # ============================================================
    # CATEGORY 2: Aimbot Detection Features
    # Aimbots create unnatural headshot/accuracy relationships
    # ============================================================
    
    # Headshot to accuracy ratio
    # Normal: ~2-3x (headshots are harder, so HS% < accuracy is normal)
    # Aimbot: Can be >5x (aimbots lock to head, inflating HS% relative to overall accuracy)
    if 'headshot_ratio' in df.columns and 'total_accuracy' in df.columns:
        df['hs_accuracy_ratio'] = df['headshot_ratio'] / (df['total_accuracy'] + 0.01)
        df['hs_accuracy_ratio'] = df['hs_accuracy_ratio'].clip(0, 10)
    
    # Headshot consistency (how close to "perfect" HS rate)
    # Pro players: 40-55% HS, Aimbots: can be 60-80%+
    if 'headshot_ratio' in df.columns:
        df['hs_anomaly'] = (df['headshot_ratio'] - 0.45).abs()  # Distance from normal
        df['suspicious_hs'] = (df['headshot_ratio'] > 0.60).astype(int)
    
    # ============================================================
    # CATEGORY 3: Weapon Skill Distribution Anomalies
    # Normal players: good with 1-2 weapon types
    # Cheaters: often unnaturally consistent across ALL weapons
    # ============================================================
    
    # Get all weapon accuracy columns
    weapon_cols = [col for col in df.columns if col.startswith('accuracy_') and col != 'total_accuracy']
    
    if len(weapon_cols) >= 3:
        # Weapon accuracy variance (low variance = suspiciously consistent)
        df['weapon_accuracy_std'] = df[weapon_cols].std(axis=1)
        df['weapon_accuracy_mean'] = df[weapon_cols].mean(axis=1)
        
        # Coefficient of variation (normalized variance)
        df['weapon_consistency'] = df['weapon_accuracy_std'] / (df['weapon_accuracy_mean'] + 0.01)
        df['weapon_consistency'] = df['weapon_consistency'].clip(0, 5)
        
        # Count weapons with >20% accuracy (unusual to be good with many weapons)
        df['weapons_mastered'] = (df[weapon_cols] > 0.20).sum(axis=1)
        
        # AWP to rifle ratio (aimbots often excel at AWP unnaturally)
        awp_col = 'accuracy_awp' if 'accuracy_awp' in df.columns else None
        rifle_cols = ['accuracy_ak47', 'accuracy_m4a1']
        rifle_cols = [c for c in rifle_cols if c in df.columns]
        
        if awp_col and rifle_cols:
            df['awp_rifle_ratio'] = df[awp_col] / (df[rifle_cols].mean(axis=1) + 0.01)
            df['awp_rifle_ratio'] = df['awp_rifle_ratio'].clip(0, 5)
    
    # ============================================================
    # CATEGORY 4: Account Age & Game Ownership Anomalies
    # Cheaters often use new/throwaway accounts
    # ============================================================
    
    if 'profile_created' in df.columns:
        # Account age in days
        now = datetime.now().timestamp()
        df['account_age_days'] = (now - df['profile_created']) / 86400
        df['account_age_days'] = df['account_age_days'].clip(0, 7300)  # Max 20 years
        
        # Is account less than 1 year old?
        df['new_account'] = (df['account_age_days'] < 365).astype(int)
        
        # Skill relative to account age (high skill + new account = suspicious)
        if 'kd_ratio' in df.columns:
            df['skill_age_ratio'] = df['kd_ratio'] / (df['account_age_days'] / 365 + 0.1)
            df['skill_age_ratio'] = df['skill_age_ratio'].clip(0, 10)
    
    if 'games_owned' in df.columns:
        # Few games owned = likely throwaway account
        df['few_games'] = (df['games_owned'] < 5).astype(int)
        
        # Skill relative to game library (cheaters often have few games)
        if 'kd_ratio' in df.columns:
            df['skill_games_ratio'] = df['kd_ratio'] / (df['games_owned'] + 1)
            df['skill_games_ratio'] = df['skill_games_ratio'].clip(0, 5)
    
    # ============================================================
    # CATEGORY 5: Performance Consistency Anomalies
    # Cheaters can have inhuman consistency
    # ============================================================
    
    if 'kills_per_round' in df.columns and 'damage_per_round' in df.columns:
        # Kills to damage efficiency (how lethal per damage dealt)
        df['kill_efficiency'] = df['kills_per_round'] / (df['damage_per_round'] / 100 + 0.01)
        df['kill_efficiency'] = df['kill_efficiency'].clip(0, 3)
    
    if 'mvp_per_round' in df.columns and 'kills_per_round' in df.columns:
        # MVP rate relative to kills (inflated MVP can indicate boosting/cheating)
        df['mvp_kill_ratio'] = df['mvp_per_round'] / (df['kills_per_round'] + 0.01)
        df['mvp_kill_ratio'] = df['mvp_kill_ratio'].clip(0, 2)
    
    # ============================================================
    # CATEGORY 6: Composite Suspicion Scores
    # Combine multiple indicators into single features
    # ============================================================
    
    # Aimbot suspicion score (combination of HS anomalies)
    aimbot_features = []
    if 'suspicious_hs' in df.columns:
        aimbot_features.append(df['suspicious_hs'])
    if 'hs_accuracy_ratio' in df.columns:
        aimbot_features.append((df['hs_accuracy_ratio'] > 3).astype(int))
    if aimbot_features:
        df['aimbot_score'] = sum(aimbot_features)
    
    # Smurf/throwaway suspicion score
    smurf_features = []
    if 'new_account' in df.columns:
        smurf_features.append(df['new_account'])
    if 'few_games' in df.columns:
        smurf_features.append(df['few_games'])
    if 'skill_per_hour' in df.columns:
        smurf_features.append((df['skill_per_hour'] > 0.5).astype(int))
    if smurf_features:
        df['smurf_score'] = sum(smurf_features)
    
    # Overall suspicion score (weighted combination)
    suspicion_features = []
    weights = []
    
    if 'aimbot_score' in df.columns:
        suspicion_features.append(df['aimbot_score'] / 2)  # Normalize to 0-1
        weights.append(0.4)  # High weight for aimbot indicators
    
    if 'smurf_score' in df.columns:
        suspicion_features.append(df['smurf_score'] / 3)  # Normalize to 0-1
        weights.append(0.3)
    
    if 'weapon_consistency' in df.columns:
        suspicion_features.append((df['weapon_consistency'] < 0.5).astype(float))  # Low variance = suspicious
        weights.append(0.3)
    
    if suspicion_features:
        df['overall_suspicion'] = sum(f * w for f, w in zip(suspicion_features, weights))
    
    # ============================================================
    # CATEGORY 7: Profile Visibility (Private profiles are suspicious)
    # ============================================================
    
    if 'profile_public' in df.columns:
        df['private_profile'] = (df['profile_public'] == 0).astype(int)
    
    # ============================================================
    # Clean up: Replace infinities and NaN
    # ============================================================
    
    df = df.replace([np.inf, -np.inf], np.nan)
    
    # Fill NaN with median for numeric columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())
    
    return df


def analyze_feature_importance_preview(df: pd.DataFrame):
    """
    Quick analysis of how engineered features differ between cheaters and legit players.
    """
    if 'vac_banned' not in df.columns:
        print("No 'vac_banned' column found for analysis")
        return
    
    cheaters = df[df['vac_banned'] == True]
    legit = df[df['vac_banned'] == False]
    
    print("\n" + "="*70)
    print("FEATURE ANALYSIS: Cheaters vs Legitimate Players")
    print("="*70)
    
    # Features to analyze
    features_of_interest = [
        'hs_accuracy_ratio', 'skill_per_hour', 'weapon_consistency',
        'skill_age_ratio', 'skill_games_ratio', 'aimbot_score',
        'smurf_score', 'overall_suspicion', 'weapons_mastered',
        'kill_efficiency', 'mvp_kill_ratio', 'awp_rifle_ratio'
    ]
    
    print(f"\n{'Feature':<25} {'Cheater Mean':>15} {'Legit Mean':>15} {'Diff %':>10}")
    print("-"*70)
    
    for feature in features_of_interest:
        if feature in df.columns:
            cheat_mean = cheaters[feature].mean()
            legit_mean = legit[feature].mean()
            diff_pct = ((cheat_mean - legit_mean) / (legit_mean + 0.001)) * 100
            
            print(f"{feature:<25} {cheat_mean:>15.4f} {legit_mean:>15.4f} {diff_pct:>+10.1f}%")
    
    print("\n" + "="*70)
    print("Features with >20% difference are strong candidates for the model")
    print("="*70)


def main():
    """
    Main function to engineer features on existing dataset.
    """
    import sys
    
    # Default input file
    input_file = "cs2_enriched_dataset.csv"
    output_file = "cs2_engineered_dataset.csv"
    
    if len(sys.argv) > 1:
        input_file = sys.argv[1]
    if len(sys.argv) > 2:
        output_file = sys.argv[2]
    
    print(f"""
╔══════════════════════════════════════════════════════════════╗
║        Advanced Feature Engineering for CS2 Anti-Cheat       ║
╠══════════════════════════════════════════════════════════════╣
║  Input:  {input_file:<50} ║
║  Output: {output_file:<50} ║
╚══════════════════════════════════════════════════════════════╝
    """)
    
    # Load dataset
    print(f"Loading {input_file}...")
    df = pd.read_csv(input_file)
    print(f"  Loaded {len(df)} players")
    print(f"  Original features: {len(df.columns)}")
    
    # Engineer features
    print("\nEngineering features...")
    df_engineered = engineer_features(df)
    print(f"  New features: {len(df_engineered.columns)}")
    print(f"  Added: {len(df_engineered.columns) - len(df.columns)} features")
    
    # Show new feature names
    new_features = set(df_engineered.columns) - set(df.columns)
    print(f"\n  New features created:")
    for feat in sorted(new_features):
        print(f"    - {feat}")
    
    # Analyze feature differences
    analyze_feature_importance_preview(df_engineered)
    
    # Save
    df_engineered.to_csv(output_file, index=False)
    print(f"\n✅ Saved engineered dataset to {output_file}")
    
    return df_engineered


if __name__ == "__main__":
    main()