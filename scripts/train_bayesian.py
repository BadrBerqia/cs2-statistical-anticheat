#!/usr/bin/env python3
"""
CS2 Anti-Cheat: Bayesian Classification
=========================================
Uses probabilistic Bayesian methods for cheat detection.

Methods:
1. Gaussian Naive Bayes - assumes feature independence
2. Calibrated Gaussian NB - Platt scaling for better probabilities
3. Gaussian Mixture Model - semi-supervised density estimation
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.naive_bayes import GaussianNB
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.mixture import GaussianMixture, BayesianGaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    precision_recall_curve, roc_curve, f1_score, recall_score,
    precision_score, average_precision_score, brier_score_loss
)
from imblearn.over_sampling import SMOTE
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
        q99, q01 = X[col].quantile(0.99), X[col].quantile(0.01)
        X[col] = X[col].clip(q01, q99)
    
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


def find_optimal_threshold(y_true, y_proba, target_fpr=0.10):
    """Find threshold that achieves target FPR."""
    results = []
    for thresh in np.arange(0.01, 0.99, 0.01):
        metrics = evaluate_at_threshold(y_true, y_proba, thresh)
        results.append({'threshold': thresh, **metrics})
    
    results_df = pd.DataFrame(results)
    
    # Find threshold for target FPR
    acceptable = results_df[results_df['fpr'] <= target_fpr]
    if len(acceptable) > 0:
        best_idx = acceptable['recall'].idxmax()
    else:
        best_idx = results_df['f1'].idxmax()
    
    return results_df.iloc[best_idx]['threshold'], results_df


def train_bayesian_models(X_train, y_train, X_test, y_test):
    """Train various Bayesian classification models."""
    
    print("\n" + "="*70)
    print("TRAINING BAYESIAN MODELS")
    print("="*70)
    
    # Standardize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # SMOTE for balance
    smote = SMOTE(sampling_strategy=0.5, random_state=42)
    X_res, y_res = smote.fit_resample(X_train_scaled, y_train)
    print(f"\nAfter SMOTE: {len(y_res)} samples ({y_res.sum()} cheaters)")
    
    results = {}
    
    # =========================================================================
    # Method 1: Gaussian Naive Bayes
    # =========================================================================
    print("\n[1] Gaussian Naive Bayes...")
    gnb = GaussianNB()
    gnb.fit(X_res, y_res)
    
    y_proba_gnb = gnb.predict_proba(X_test_scaled)[:, 1]
    roc_auc_gnb = roc_auc_score(y_test, y_proba_gnb)
    brier_gnb = brier_score_loss(y_test, y_proba_gnb)
    
    print(f"    ROC-AUC: {roc_auc_gnb:.3f}")
    print(f"    Brier Score: {brier_gnb:.3f} (lower is better)")
    results['Gaussian NB'] = {
        'model': gnb,
        'proba': y_proba_gnb,
        'roc_auc': roc_auc_gnb,
        'brier': brier_gnb
    }
    
    # =========================================================================
    # Method 2: Calibrated Gaussian NB (Platt Scaling)
    # =========================================================================
    print("\n[2] Calibrated Gaussian NB (Platt Scaling)...")
    gnb_platt = CalibratedClassifierCV(GaussianNB(), method='sigmoid', cv=5)
    gnb_platt.fit(X_res, y_res)
    
    y_proba_platt = gnb_platt.predict_proba(X_test_scaled)[:, 1]
    roc_auc_platt = roc_auc_score(y_test, y_proba_platt)
    brier_platt = brier_score_loss(y_test, y_proba_platt)
    
    print(f"    ROC-AUC: {roc_auc_platt:.3f}")
    print(f"    Brier Score: {brier_platt:.3f}")
    results['Calibrated NB (Platt)'] = {
        'model': gnb_platt,
        'proba': y_proba_platt,
        'roc_auc': roc_auc_platt,
        'brier': brier_platt
    }
    
    # =========================================================================
    # Method 3: Calibrated Gaussian NB (Isotonic Regression)
    # =========================================================================
    print("\n[3] Calibrated Gaussian NB (Isotonic)...")
    gnb_iso = CalibratedClassifierCV(GaussianNB(), method='isotonic', cv=5)
    gnb_iso.fit(X_res, y_res)
    
    y_proba_iso = gnb_iso.predict_proba(X_test_scaled)[:, 1]
    roc_auc_iso = roc_auc_score(y_test, y_proba_iso)
    brier_iso = brier_score_loss(y_test, y_proba_iso)
    
    print(f"    ROC-AUC: {roc_auc_iso:.3f}")
    print(f"    Brier Score: {brier_iso:.3f}")
    results['Calibrated NB (Isotonic)'] = {
        'model': gnb_iso,
        'proba': y_proba_iso,
        'roc_auc': roc_auc_iso,
        'brier': brier_iso
    }
    
    # =========================================================================
    # Method 4: Gaussian Mixture Model (Semi-supervised)
    # =========================================================================
    print("\n[4] Gaussian Mixture Model (Semi-supervised)...")
    
    # Fit GMM on legitimate players
    X_legit = X_train_scaled[y_train == 0]
    
    gmm = GaussianMixture(
        n_components=5,
        covariance_type='full',
        random_state=42,
        n_init=3
    )
    gmm.fit(X_legit)
    
    # Score test data
    log_proba = gmm.score_samples(X_test_scaled)
    # Invert: lower score = less "normal" = more likely cheater
    y_proba_gmm = 1 - (log_proba - log_proba.min()) / (log_proba.max() - log_proba.min())
    
    roc_auc_gmm = roc_auc_score(y_test, y_proba_gmm)
    brier_gmm = brier_score_loss(y_test, y_proba_gmm)
    
    print(f"    ROC-AUC: {roc_auc_gmm:.3f}")
    print(f"    Brier Score: {brier_gmm:.3f}")
    results['GMM (Semi-supervised)'] = {
        'model': gmm,
        'proba': y_proba_gmm,
        'roc_auc': roc_auc_gmm,
        'brier': brier_gmm
    }
    
    # =========================================================================
    # Method 5: Bayesian Gaussian Mixture Model
    # =========================================================================
    print("\n[5] Bayesian Gaussian Mixture Model...")
    
    bgmm = BayesianGaussianMixture(
        n_components=5,
        covariance_type='full',
        random_state=42,
        n_init=3,
        weight_concentration_prior_type='dirichlet_process'
    )
    bgmm.fit(X_legit)
    
    log_proba_bgmm = bgmm.score_samples(X_test_scaled)
    y_proba_bgmm = 1 - (log_proba_bgmm - log_proba_bgmm.min()) / (log_proba_bgmm.max() - log_proba_bgmm.min())
    
    roc_auc_bgmm = roc_auc_score(y_test, y_proba_bgmm)
    brier_bgmm = brier_score_loss(y_test, y_proba_bgmm)
    
    print(f"    ROC-AUC: {roc_auc_bgmm:.3f}")
    print(f"    Brier Score: {brier_bgmm:.3f}")
    results['Bayesian GMM'] = {
        'model': bgmm,
        'proba': y_proba_bgmm,
        'roc_auc': roc_auc_bgmm,
        'brier': brier_bgmm
    }
    
    # Select best model
    best_name = max(results.keys(), key=lambda k: results[k]['roc_auc'])
    print(f"\n✅ Best Bayesian method: {best_name} (ROC-AUC: {results[best_name]['roc_auc']:.3f})")
    
    return results, scaler, best_name


def plot_results(y_test, results, best_name, threshold, metrics, results_df):
    """Create comprehensive visualization."""
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    fig.suptitle('Bayesian Classification Results', fontsize=16, fontweight='bold')
    
    best_proba = results[best_name]['proba']
    
    # 1. ROC Curves for all methods
    ax = axes[0, 0]
    colors = plt.cm.tab10(np.linspace(0, 1, len(results)))
    for (name, data), color in zip(results.items(), colors):
        fpr, tpr, _ = roc_curve(y_test, data['proba'])
        style = '-' if name == best_name else '--'
        lw = 2.5 if name == best_name else 1.5
        ax.plot(fpr, tpr, linestyle=style, lw=lw, color=color,
                label=f'{name} (AUC={data["roc_auc"]:.3f})')
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.3)
    ax.axvline(x=0.10, color='gray', ls=':', alpha=0.5)
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title('ROC Curves - All Bayesian Methods', fontsize=14)
    ax.legend(loc='lower right', fontsize=8)
    ax.grid(True, alpha=0.3)
    
    # 2. Precision-Recall Curve (best model)
    ax = axes[0, 1]
    precision, recall, _ = precision_recall_curve(y_test, best_proba)
    ap = average_precision_score(y_test, best_proba)
    ax.plot(recall, precision, 'b-', lw=2, label=f'AP={ap:.3f}')
    ax.fill_between(recall, precision, alpha=0.2)
    ax.set_xlabel('Recall', fontsize=12)
    ax.set_ylabel('Precision', fontsize=12)
    ax.set_title(f'Precision-Recall Curve ({best_name})', fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 3. Calibration Curve
    ax = axes[0, 2]
    for (name, data), color in zip(results.items(), colors):
        if 'GMM' not in name:  # GMM scores aren't true probabilities
            prob_true, prob_pred = calibration_curve(y_test, data['proba'], n_bins=10)
            style = '-o' if name == best_name else '--'
            ax.plot(prob_pred, prob_true, style, color=color, label=f'{name}')
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.3, label='Perfect calibration')
    ax.set_xlabel('Mean Predicted Probability', fontsize=12)
    ax.set_ylabel('Fraction of Positives', fontsize=12)
    ax.set_title('Calibration Curves', fontsize=14)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    
    # 4. Confusion Matrix
    ax = axes[1, 0]
    cm = np.array([[metrics['tn'], metrics['fp']], [metrics['fn'], metrics['tp']]])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['Pred Legit', 'Pred Cheater'],
                yticklabels=['Actual Legit', 'Actual Cheater'],
                annot_kws={'size': 14})
    ax.set_title(f'Confusion Matrix ({best_name})', fontsize=14)
    
    # 5. Score Distribution
    ax = axes[1, 1]
    legit_scores = best_proba[y_test == 0]
    cheat_scores = best_proba[y_test == 1]
    
    ax.hist(legit_scores, bins=50, alpha=0.6, label='Legitimate', color='green', density=True)
    ax.hist(cheat_scores, bins=50, alpha=0.6, label='Cheaters', color='red', density=True)
    ax.axvline(x=threshold, color='black', ls='--', lw=2, label=f'Threshold={threshold:.2f}')
    ax.set_xlabel('Cheater Probability', fontsize=12)
    ax.set_ylabel('Density', fontsize=12)
    ax.set_title('Probability Distribution', fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 6. Model Comparison (ROC-AUC and Brier Score)
    ax = axes[1, 2]
    methods = list(results.keys())
    x = np.arange(len(methods))
    width = 0.35
    
    aucs = [results[m]['roc_auc'] for m in methods]
    # Invert Brier score (1 - brier) so higher is better for visualization
    briers_inv = [1 - results[m]['brier'] for m in methods]
    
    bars1 = ax.bar(x - width/2, aucs, width, label='ROC-AUC', color='steelblue')
    bars2 = ax.bar(x + width/2, briers_inv, width, label='1 - Brier Score', color='coral')
    
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Model Comparison', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace(' ', '\n') for m in methods], fontsize=8)
    ax.legend()
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig('model_evaluation_bayesian.png', dpi=150, bbox_inches='tight')
    print("\n📊 Saved plots to model_evaluation_bayesian.png")


def main():
    print("""
╔══════════════════════════════════════════════════════════════════════╗
║         CS2 Anti-Cheat: BAYESIAN CLASSIFICATION                      ║
╠══════════════════════════════════════════════════════════════════════╣
║  Methods:                                                            ║
║  1. Gaussian Naive Bayes                                             ║
║  2. Calibrated Gaussian NB (Platt Scaling)                           ║
║  3. Calibrated Gaussian NB (Isotonic Regression)                     ║
║  4. Gaussian Mixture Model (Semi-supervised)                         ║
║  5. Bayesian Gaussian Mixture Model                                  ║
╚══════════════════════════════════════════════════════════════════════╝
    """)
    
    # Load data
    X, y, features = load_data()
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\nTrain: {len(X_train)} ({y_train.sum()} cheaters)")
    print(f"Test: {len(X_test)} ({y_test.sum()} cheaters)")
    
    # Train all Bayesian models
    results, scaler, best_name = train_bayesian_models(X_train, y_train, X_test, y_test)
    
    # Get best model's probabilities
    best_proba = results[best_name]['proba']
    best_roc_auc = results[best_name]['roc_auc']
    
    # Find optimal threshold
    threshold, results_df = find_optimal_threshold(y_test, best_proba, target_fpr=0.10)
    
    # Evaluate at optimal threshold
    metrics = evaluate_at_threshold(y_test, best_proba, threshold)
    metrics['roc_auc'] = best_roc_auc
    metrics['threshold'] = threshold
    
    # Print results
    print("\n" + "="*70)
    print(f"FINAL EVALUATION - {best_name} (Threshold: {threshold:.2f})")
    print("="*70)
    
    y_pred = (best_proba >= threshold).astype(int)
    print("\n" + classification_report(y_test, y_pred, target_names=['Legitimate', 'Cheater']))
    
    # Plot
    plot_results(y_test, results, best_name, threshold, metrics, results_df)
    
    # Save models
    joblib.dump({
        'models': {name: data['model'] for name, data in results.items()},
        'best_model_name': best_name,
        'scaler': scaler,
        'threshold': threshold,
        'features': features
    }, 'cs2_bayesian_model.joblib')
    print("\n✅ Saved models to cs2_bayesian_model.joblib")
    
    # Summary table
    print("\n" + "="*70)
    print("ALL BAYESIAN METHODS COMPARISON")
    print("="*70)
    print(f"\n{'Method':<30} | {'ROC-AUC':>8} | {'Brier':>8}")
    print("-" * 55)
    for name, data in results.items():
        marker = "✓" if name == best_name else " "
        print(f"{marker} {name:<28} | {data['roc_auc']:>8.3f} | {data['brier']:>8.3f}")
    
    # Final summary
    print(f"""
╔══════════════════════════════════════════════════════════════════════╗
║                   BAYESIAN CLASSIFICATION RESULTS                    ║
╠══════════════════════════════════════════════════════════════════════╣
║  Best Method:         {best_name:<44} ║
║  ROC-AUC:             {best_roc_auc:.3f}                                           ║
║  Optimal Threshold:   {threshold:.2f}                                            ║
║  Cheaters caught:     {metrics['tp']:>3}/{metrics['tp']+metrics['fn']:<3} ({metrics['recall']*100:.1f}%)                             ║
║  False positives:     {metrics['fp']:>3}/{metrics['fp']+metrics['tn']:<3} ({metrics['fpr']*100:.1f}%)                              ║
║  Precision:           {metrics['precision']*100:.1f}%                                           ║
║  F1 Score:            {metrics['f1']:.3f}                                           ║
╚══════════════════════════════════════════════════════════════════════╝
    """)
    
    # Analysis
    print("\n📝 ANALYSIS:")
    print(f"   • Gaussian NB assumes feature independence (may not hold)")
    print(f"   • Calibration improves probability estimates (lower Brier score)")
    print(f"   • GMM-based methods use density estimation (semi-supervised)")
    print(f"   • Best for: uncertainty quantification, interpretable probabilities")


if __name__ == "__main__":
    main()