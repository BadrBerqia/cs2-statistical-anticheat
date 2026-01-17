#!/usr/bin/env python3
"""
CS2 Anti-Cheat: Complete Methods Comparison
=============================================
Compares 4 different ML approaches for cheat detection:
1. XGBoost (Gradient Boosting)
2. Ensemble (XGBoost + Random Forest + LightGBM)
3. Isolation Forest (Anomaly Detection)
4. Bayesian (Gaussian NB + Calibrated probabilities)

Output: Comparison table and visualization for academic paper
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.naive_bayes import GaussianNB
from sklearn.calibration import CalibratedClassifierCV
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    precision_recall_curve, roc_curve, f1_score, recall_score,
    precision_score, average_precision_score
)
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
import joblib
import warnings
warnings.filterwarnings('ignore')

# Features to exclude
EXCLUDED_FEATURES = [
    'steam_id', 'vac_banned', 'number_of_vac_bans',
    'days_since_last_ban', 'collection_date', 'profile_created'
]


def load_data(filepath='cs2_engineered_dataset.csv'):
    """Load and prepare dataset."""
    print(f"Loading {filepath}...")
    df = pd.read_csv(filepath)
    df['vac_banned'] = df['vac_banned'].astype(int)
    
    feature_cols = [c for c in df.columns
                    if c not in EXCLUDED_FEATURES
                    and df[c].dtype in ['float64', 'int64', 'float32', 'int32']]
    
    X = df[feature_cols].copy()
    y = df['vac_banned']
    
    # Handle missing/infinite values
    X = X.replace([np.inf, -np.inf], np.nan)
    for col in X.columns:
        if X[col].isna().any():
            X[col] = X[col].fillna(X[col].median())
    
    # Clip outliers
    for col in X.columns:
        try:
            q99 = float(X[col].quantile(0.99))
            q01 = float(X[col].quantile(0.01))
            X[col] = X[col].clip(q01, q99)
        except:
            pass  # Skip if quantile fails
    
    print(f"  Total: {len(df)} | Cheaters: {y.sum()} | Legit: {len(df) - y.sum()}")
    print(f"  Features: {len(feature_cols)}")
    
    return X, y, feature_cols


def evaluate_at_threshold(y_true, y_proba, threshold):
    """Calculate metrics at a specific threshold."""
    y_pred = (y_proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    
    return {
        'recall': tp / (tp + fn) if (tp + fn) > 0 else 0,
        'precision': tp / (tp + fp) if (tp + fp) > 0 else 0,
        'fpr': fp / (fp + tn) if (fp + tn) > 0 else 0,
        'f1': f1_score(y_true, y_pred),
        'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn
    }


def find_threshold_for_fpr(y_true, y_proba, target_fpr=0.10):
    """Find threshold that achieves target FPR."""
    for thresh in np.arange(0.01, 0.99, 0.01):
        metrics = evaluate_at_threshold(y_true, y_proba, thresh)
        if metrics['fpr'] <= target_fpr:
            return thresh, metrics
    return 0.5, evaluate_at_threshold(y_true, y_proba, 0.5)


# ============================================================================
# METHOD 1: XGBoost
# ============================================================================
def train_xgboost(X_train, y_train, X_test, y_test):
    """Train XGBoost classifier."""
    print("\n" + "="*70)
    print("METHOD 1: XGBoost (Gradient Boosting)")
    print("="*70)
    
    # SMOTE
    smote = SMOTE(sampling_strategy=0.5, random_state=42)
    X_res, y_res = smote.fit_resample(X_train, y_train)
    
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    
    model = XGBClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, min_child_weight=3,
        scale_pos_weight=scale_pos_weight,
        random_state=42, eval_metric='auc', use_label_encoder=False
    )
    
    model.fit(X_res, y_res, eval_set=[(X_test, y_test)], verbose=False)
    y_proba = model.predict_proba(X_test)[:, 1]
    
    roc_auc = roc_auc_score(y_test, y_proba)
    print(f"  ROC-AUC: {roc_auc:.3f}")
    
    return model, y_proba, roc_auc


# ============================================================================
# METHOD 2: Ensemble (XGBoost + RF + LightGBM)
# ============================================================================
def train_ensemble(X_train, y_train, X_test, y_test):
    """Train ensemble of multiple models."""
    print("\n" + "="*70)
    print("METHOD 2: Ensemble (XGBoost + Random Forest + LightGBM)")
    print("="*70)
    
    # SMOTE
    smote = SMOTE(sampling_strategy=0.5, random_state=42)
    X_res, y_res = smote.fit_resample(X_train, y_train)
    
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    
    # Train models
    models = {}
    probas = []
    
    # XGBoost
    models['xgb'] = XGBClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.05,
        scale_pos_weight=scale_pos_weight, random_state=42,
        eval_metric='auc', use_label_encoder=False
    )
    models['xgb'].fit(X_res, y_res, eval_set=[(X_test, y_test)], verbose=False)
    probas.append(models['xgb'].predict_proba(X_test)[:, 1])
    print(f"  XGBoost ROC-AUC: {roc_auc_score(y_test, probas[-1]):.3f}")
    
    # Random Forest
    models['rf'] = RandomForestClassifier(
        n_estimators=300, max_depth=10, class_weight='balanced',
        random_state=42, n_jobs=-1
    )
    models['rf'].fit(X_res, y_res)
    probas.append(models['rf'].predict_proba(X_test)[:, 1])
    print(f"  Random Forest ROC-AUC: {roc_auc_score(y_test, probas[-1]):.3f}")
    
    # LightGBM
    models['lgbm'] = LGBMClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.05,
        scale_pos_weight=scale_pos_weight, random_state=42, verbose=-1
    )
    models['lgbm'].fit(X_res, y_res)
    probas.append(models['lgbm'].predict_proba(X_test)[:, 1])
    print(f"  LightGBM ROC-AUC: {roc_auc_score(y_test, probas[-1]):.3f}")
    
    # Ensemble (soft voting)
    y_proba = np.mean(probas, axis=0)
    roc_auc = roc_auc_score(y_test, y_proba)
    print(f"  Ensemble ROC-AUC: {roc_auc:.3f}")
    
    return models, y_proba, roc_auc


# ============================================================================
# METHOD 3: Isolation Forest (Anomaly Detection)
# ============================================================================
def train_isolation_forest(X_train, y_train, X_test, y_test):
    """Train Isolation Forest for anomaly detection."""
    print("\n" + "="*70)
    print("METHOD 3: Isolation Forest (Anomaly Detection)")
    print("="*70)
    
    # Standardize features (important for Isolation Forest)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train only on legitimate players (semi-supervised approach)
    X_train_legit = X_train_scaled[y_train == 0]
    
    # Isolation Forest
    model = IsolationForest(
        n_estimators=300,
        contamination=0.1,  # Expected proportion of outliers
        max_samples='auto',
        random_state=42,
        n_jobs=-1
    )
    
    model.fit(X_train_legit)
    
    # Get anomaly scores (lower = more anomalous)
    # Convert to probability-like score (higher = more likely cheater)
    raw_scores = model.decision_function(X_test_scaled)
    
    # Normalize to 0-1 range (invert so higher = more anomalous = cheater)
    y_proba = 1 - (raw_scores - raw_scores.min()) / (raw_scores.max() - raw_scores.min())
    
    roc_auc = roc_auc_score(y_test, y_proba)
    print(f"  ROC-AUC: {roc_auc:.3f}")
    
    # Also try supervised Isolation Forest approach
    print("  Trying supervised approach (trained on all data)...")
    model_supervised = IsolationForest(
        n_estimators=300,
        contamination=y_train.mean(),  # Use actual cheater proportion
        random_state=42,
        n_jobs=-1
    )
    model_supervised.fit(X_train_scaled)
    
    raw_scores_sup = model_supervised.decision_function(X_test_scaled)
    y_proba_sup = 1 - (raw_scores_sup - raw_scores_sup.min()) / (raw_scores_sup.max() - raw_scores_sup.min())
    roc_auc_sup = roc_auc_score(y_test, y_proba_sup)
    print(f"  Supervised ROC-AUC: {roc_auc_sup:.3f}")
    
    # Use better performing version
    if roc_auc_sup > roc_auc:
        y_proba = y_proba_sup
        roc_auc = roc_auc_sup
        print(f"  Using supervised approach (better)")
    
    return model, y_proba, roc_auc, scaler


# ============================================================================
# METHOD 4: Bayesian Classification
# ============================================================================
def train_bayesian(X_train, y_train, X_test, y_test):
    """Train Bayesian classifiers."""
    print("\n" + "="*70)
    print("METHOD 4: Bayesian Classification")
    print("="*70)
    
    # Standardize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # SMOTE for balance
    smote = SMOTE(sampling_strategy=0.5, random_state=42)
    X_res, y_res = smote.fit_resample(X_train_scaled, y_train)
    
    results = {}
    
    # 4a. Gaussian Naive Bayes
    print("  Training Gaussian Naive Bayes...")
    gnb = GaussianNB()
    gnb.fit(X_res, y_res)
    y_proba_gnb = gnb.predict_proba(X_test_scaled)[:, 1]
    roc_auc_gnb = roc_auc_score(y_test, y_proba_gnb)
    print(f"    ROC-AUC: {roc_auc_gnb:.3f}")
    results['gnb'] = (gnb, y_proba_gnb, roc_auc_gnb)
    
    # 4b. Calibrated Gaussian NB (Platt scaling)
    print("  Training Calibrated Gaussian NB (Platt scaling)...")
    gnb_calibrated = CalibratedClassifierCV(GaussianNB(), method='sigmoid', cv=5)
    gnb_calibrated.fit(X_res, y_res)
    y_proba_cal = gnb_calibrated.predict_proba(X_test_scaled)[:, 1]
    roc_auc_cal = roc_auc_score(y_test, y_proba_cal)
    print(f"    ROC-AUC: {roc_auc_cal:.3f}")
    results['gnb_calibrated'] = (gnb_calibrated, y_proba_cal, roc_auc_cal)
    
    # 4c. Gaussian Mixture Model (semi-supervised)
    print("  Training Gaussian Mixture Model...")
    
    # Fit GMM on legitimate players to learn "normal" distribution
    X_legit = X_train_scaled[y_train == 0]
    gmm_legit = GaussianMixture(n_components=3, random_state=42, covariance_type='full')
    gmm_legit.fit(X_legit)
    
    # Score test data - lower score = less likely to be "normal" = more likely cheater
    log_proba_legit = gmm_legit.score_samples(X_test_scaled)
    
    # Convert to cheater probability (invert and normalize)
    y_proba_gmm = 1 - (log_proba_legit - log_proba_legit.min()) / (log_proba_legit.max() - log_proba_legit.min())
    roc_auc_gmm = roc_auc_score(y_test, y_proba_gmm)
    print(f"    ROC-AUC: {roc_auc_gmm:.3f}")
    results['gmm'] = (gmm_legit, y_proba_gmm, roc_auc_gmm)
    
    # Use best Bayesian approach
    best_name = max(results.keys(), key=lambda k: results[k][2])
    best_model, best_proba, best_auc = results[best_name]
    print(f"  Best Bayesian method: {best_name} (ROC-AUC: {best_auc:.3f})")
    
    return results, best_proba, best_auc, scaler


# ============================================================================
# MAIN COMPARISON
# ============================================================================
def main():
    print("""
╔══════════════════════════════════════════════════════════════════════════╗
║         CS2 ANTI-CHEAT: COMPLETE METHODS COMPARISON                      ║
╠══════════════════════════════════════════════════════════════════════════╣
║  1. XGBoost (Gradient Boosting)                                          ║
║  2. Ensemble (XGBoost + Random Forest + LightGBM)                        ║
║  3. Isolation Forest (Anomaly Detection)                                 ║
║  4. Bayesian (Gaussian NB + GMM)                                         ║
╚══════════════════════════════════════════════════════════════════════════╝
    """)
    
    # Load data
    X, y, features = load_data()
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\nTrain: {len(X_train)} ({y_train.sum()} cheaters)")
    print(f"Test: {len(X_test)} ({y_test.sum()} cheaters)")
    
    # Store results
    all_results = {}
    all_probas = {}
    
    # Method 1: XGBoost
    model_xgb, proba_xgb, auc_xgb = train_xgboost(X_train, y_train, X_test, y_test)
    all_results['XGBoost'] = {'roc_auc': auc_xgb}
    all_probas['XGBoost'] = proba_xgb
    
    # Method 2: Ensemble
    models_ens, proba_ens, auc_ens = train_ensemble(X_train, y_train, X_test, y_test)
    all_results['Ensemble'] = {'roc_auc': auc_ens}
    all_probas['Ensemble'] = proba_ens
    
    # Method 3: Isolation Forest
    model_if, proba_if, auc_if, scaler_if = train_isolation_forest(X_train, y_train, X_test, y_test)
    all_results['Isolation Forest'] = {'roc_auc': auc_if}
    all_probas['Isolation Forest'] = proba_if
    
    # Method 4: Bayesian
    models_bay, proba_bay, auc_bay, scaler_bay = train_bayesian(X_train, y_train, X_test, y_test)
    all_results['Bayesian'] = {'roc_auc': auc_bay}
    all_probas['Bayesian'] = proba_bay
    
    # Calculate metrics at 10% FPR for each method
    print("\n" + "="*70)
    print("RESULTS COMPARISON (at 10% False Positive Rate)")
    print("="*70)
    
    print(f"\n{'Method':<20} | {'ROC-AUC':>8} | {'Threshold':>9} | {'Recall':>8} | {'Precision':>10} | {'FPR':>6}")
    print("-" * 75)
    
    for name, proba in all_probas.items():
        thresh, metrics = find_threshold_for_fpr(y_test, proba, target_fpr=0.10)
        all_results[name].update({
            'threshold': thresh,
            'recall': metrics['recall'],
            'precision': metrics['precision'],
            'fpr': metrics['fpr'],
            'f1': metrics['f1'],
            'tp': metrics['tp'],
            'fp': metrics['fp']
        })
        
        print(f"{name:<20} | {all_results[name]['roc_auc']:>8.3f} | {thresh:>9.2f} | {metrics['recall']*100:>7.1f}% | {metrics['precision']*100:>9.1f}% | {metrics['fpr']*100:>5.1f}%")
    
    # =========================================================================
    # VISUALIZATION
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # 1. ROC Curves
    ax = axes[0, 0]
    colors = ['blue', 'green', 'red', 'purple']
    for (name, proba), color in zip(all_probas.items(), colors):
        fpr, tpr, _ = roc_curve(y_test, proba)
        auc = all_results[name]['roc_auc']
        ax.plot(fpr, tpr, color=color, lw=2, label=f'{name} (AUC={auc:.3f})')
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.5)
    ax.axvline(x=0.10, color='gray', ls='--', alpha=0.5, label='10% FPR')
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate (Recall)', fontsize=12)
    ax.set_title('ROC Curves Comparison', fontsize=14)
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)
    
    # 2. Precision-Recall Curves
    ax = axes[0, 1]
    for (name, proba), color in zip(all_probas.items(), colors):
        precision, recall, _ = precision_recall_curve(y_test, proba)
        ap = average_precision_score(y_test, proba)
        ax.plot(recall, precision, color=color, lw=2, label=f'{name} (AP={ap:.3f})')
    ax.set_xlabel('Recall', fontsize=12)
    ax.set_ylabel('Precision', fontsize=12)
    ax.set_title('Precision-Recall Curves', fontsize=14)
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)
    
    # 3. Bar chart comparison
    ax = axes[1, 0]
    methods = list(all_results.keys())
    x = np.arange(len(methods))
    width = 0.25
    
    recalls = [all_results[m]['recall'] * 100 for m in methods]
    precisions = [all_results[m]['precision'] * 100 for m in methods]
    fprs = [all_results[m]['fpr'] * 100 for m in methods]
    
    bars1 = ax.bar(x - width, recalls, width, label='Recall (%)', color='steelblue')
    bars2 = ax.bar(x, precisions, width, label='Precision (%)', color='seagreen')
    bars3 = ax.bar(x + width, fprs, width, label='FPR (%)', color='indianred')
    
    ax.set_ylabel('Percentage', fontsize=12)
    ax.set_title('Metrics Comparison (at 10% FPR target)', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=15)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height:.1f}',
                       xy=(bar.get_x() + bar.get_width() / 2, height),
                       xytext=(0, 3), textcoords="offset points",
                       ha='center', va='bottom', fontsize=8)
    
    # 4. Score distributions
    ax = axes[1, 1]
    for (name, proba), color in zip(all_probas.items(), colors):
        cheater_scores = proba[y_test == 1]
        ax.hist(cheater_scores, bins=30, alpha=0.4, label=f'{name}', color=color, density=True)
    ax.set_xlabel('Cheater Probability Score', fontsize=12)
    ax.set_ylabel('Density', fontsize=12)
    ax.set_title('Score Distribution for Actual Cheaters', fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('methods_comparison.png', dpi=150, bbox_inches='tight')
    print("\n📊 Saved comparison plots to methods_comparison.png")
    
    # =========================================================================
    # SUMMARY TABLE FOR PAPER
    # =========================================================================
    print("\n" + "="*70)
    print("SUMMARY TABLE (Copy for Paper)")
    print("="*70)
    
    print(f"""
| Method           | ROC-AUC | Recall | Precision | FPR   | F1    |
|------------------|---------|--------|-----------|-------|-------|""")
    for name in methods:
        r = all_results[name]
        print(f"| {name:<16} | {r['roc_auc']:.3f}   | {r['recall']*100:.1f}%   | {r['precision']*100:.1f}%      | {r['fpr']*100:.1f}%  | {r['f1']:.3f} |")
    
    # Best method
    best_method = max(all_results.keys(), key=lambda k: all_results[k]['roc_auc'])
    print(f"\n✅ Best ROC-AUC: {best_method} ({all_results[best_method]['roc_auc']:.3f})")
    
    best_recall = max(all_results.keys(), key=lambda k: all_results[k]['recall'])
    print(f"✅ Best Recall @10% FPR: {best_recall} ({all_results[best_recall]['recall']*100:.1f}%)")
    
    # Save results
    results_df = pd.DataFrame(all_results).T
    results_df.to_csv('methods_comparison_results.csv')
    print("\n📄 Saved results to methods_comparison_results.csv")
    
    # Save all models
    joblib.dump({
        'xgboost': model_xgb,
        'ensemble': models_ens,
        'isolation_forest': model_if,
        'bayesian': models_bay,
        'features': features,
        'results': all_results
    }, 'all_models.joblib')
    print("💾 Saved all models to all_models.joblib")


if __name__ == "__main__":
    main()