#!/usr/bin/env python3
"""
CS2 Anti-Cheat: Isolation Forest (Anomaly Detection)
======================================================
Detects cheaters as anomalies/outliers in player behavior.

Approach: Train on legitimate players only, flag outliers as potential cheaters.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    precision_recall_curve, roc_curve, f1_score, recall_score,
    precision_score, average_precision_score
)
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


def train_isolation_forest(X_train, y_train, X_test, y_test):
    """Train Isolation Forest models."""
    
    print("\n" + "="*70)
    print("TRAINING ISOLATION FOREST")
    print("="*70)
    
    # Standardize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    results = {}
    
    # =========================================================================
    # Approach 1: Semi-supervised (train only on legitimate players)
    # =========================================================================
    print("\n[1] Semi-supervised approach (train on legit only)...")
    X_train_legit = X_train_scaled[y_train == 0]
    
    model_semi = IsolationForest(
        n_estimators=300,
        contamination=0.05,  # Expect 5% outliers in normal data
        max_samples='auto',
        max_features=0.8,
        bootstrap=True,
        random_state=42,
        n_jobs=-1
    )
    model_semi.fit(X_train_legit)
    
    # Get anomaly scores
    raw_scores = model_semi.decision_function(X_test_scaled)
    # Invert and normalize (higher = more anomalous = more likely cheater)
    y_proba_semi = 1 - (raw_scores - raw_scores.min()) / (raw_scores.max() - raw_scores.min())
    
    roc_auc_semi = roc_auc_score(y_test, y_proba_semi)
    print(f"    ROC-AUC: {roc_auc_semi:.3f}")
    results['semi_supervised'] = (model_semi, y_proba_semi, roc_auc_semi)
    
    # =========================================================================
    # Approach 2: Supervised-style (use contamination = cheater ratio)
    # =========================================================================
    print("\n[2] Supervised-style approach (all data, known contamination)...")
    contamination = y_train.mean()
    
    model_sup = IsolationForest(
        n_estimators=300,
        contamination=contamination,
        max_samples='auto',
        max_features=0.8,
        bootstrap=True,
        random_state=42,
        n_jobs=-1
    )
    model_sup.fit(X_train_scaled)
    
    raw_scores_sup = model_sup.decision_function(X_test_scaled)
    y_proba_sup = 1 - (raw_scores_sup - raw_scores_sup.min()) / (raw_scores_sup.max() - raw_scores_sup.min())
    
    roc_auc_sup = roc_auc_score(y_test, y_proba_sup)
    print(f"    ROC-AUC: {roc_auc_sup:.3f}")
    results['supervised'] = (model_sup, y_proba_sup, roc_auc_sup)
    
    # =========================================================================
    # Approach 3: Extended Isolation Forest parameters
    # =========================================================================
    print("\n[3] Tuned Isolation Forest...")
    model_tuned = IsolationForest(
        n_estimators=500,
        contamination=0.08,
        max_samples=256,
        max_features=1.0,
        bootstrap=False,
        random_state=42,
        n_jobs=-1
    )
    model_tuned.fit(X_train_legit)
    
    raw_scores_tuned = model_tuned.decision_function(X_test_scaled)
    y_proba_tuned = 1 - (raw_scores_tuned - raw_scores_tuned.min()) / (raw_scores_tuned.max() - raw_scores_tuned.min())
    
    roc_auc_tuned = roc_auc_score(y_test, y_proba_tuned)
    print(f"    ROC-AUC: {roc_auc_tuned:.3f}")
    results['tuned'] = (model_tuned, y_proba_tuned, roc_auc_tuned)
    
    # Select best model
    best_name = max(results.keys(), key=lambda k: results[k][2])
    best_model, best_proba, best_auc = results[best_name]
    print(f"\n✅ Best approach: {best_name} (ROC-AUC: {best_auc:.3f})")
    
    return best_model, best_proba, best_auc, scaler, results


def plot_results(y_test, y_proba, results_df, metrics, all_results):
    """Create comprehensive visualization."""
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    fig.suptitle('Isolation Forest - Anomaly Detection Results', fontsize=16, fontweight='bold')
    
    # 1. ROC Curve
    ax = axes[0, 0]
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    ax.plot(fpr, tpr, 'b-', lw=2, label=f'ROC (AUC={metrics["roc_auc"]:.3f})')
    ax.plot([0, 1], [0, 1], 'r--', alpha=0.5)
    ax.axvline(x=0.10, color='g', ls='--', alpha=0.5, label='10% FPR')
    ax.fill_between(fpr, tpr, alpha=0.2)
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate (Recall)', fontsize=12)
    ax.set_title('ROC Curve', fontsize=14)
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)
    
    # 2. Precision-Recall Curve
    ax = axes[0, 1]
    precision, recall, _ = precision_recall_curve(y_test, y_proba)
    ap = average_precision_score(y_test, y_proba)
    ax.plot(recall, precision, 'b-', lw=2, label=f'AP={ap:.3f}')
    ax.fill_between(recall, precision, alpha=0.2)
    ax.set_xlabel('Recall', fontsize=12)
    ax.set_ylabel('Precision', fontsize=12)
    ax.set_title('Precision-Recall Curve', fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 3. Threshold Analysis
    ax = axes[0, 2]
    ax.plot(results_df['threshold'], results_df['recall'], 'b-', lw=2, label='Recall')
    ax.plot(results_df['threshold'], results_df['precision'], 'g-', lw=2, label='Precision')
    ax.plot(results_df['threshold'], results_df['fpr'], 'r-', lw=2, label='FPR')
    ax.plot(results_df['threshold'], results_df['f1'], 'm--', lw=2, label='F1')
    ax.axhline(y=0.10, color='r', ls=':', alpha=0.5)
    ax.set_xlabel('Threshold', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Metrics vs Threshold', fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 4. Confusion Matrix
    ax = axes[1, 0]
    cm = np.array([[metrics['tn'], metrics['fp']], [metrics['fn'], metrics['tp']]])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['Pred Normal', 'Pred Anomaly'],
                yticklabels=['Actual Legit', 'Actual Cheater'],
                annot_kws={'size': 14})
    ax.set_title('Confusion Matrix', fontsize=14)
    
    # 5. Score Distribution
    ax = axes[1, 1]
    legit_scores = y_proba[y_test == 0]
    cheat_scores = y_proba[y_test == 1]
    
    ax.hist(legit_scores, bins=50, alpha=0.6, label='Legitimate', color='green', density=True)
    ax.hist(cheat_scores, bins=50, alpha=0.6, label='Cheaters', color='red', density=True)
    ax.axvline(x=metrics['threshold'], color='black', ls='--', lw=2, label=f'Threshold={metrics["threshold"]:.2f}')
    ax.set_xlabel('Anomaly Score', fontsize=12)
    ax.set_ylabel('Density', fontsize=12)
    ax.set_title('Anomaly Score Distribution', fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 6. Compare all Isolation Forest approaches
    ax = axes[1, 2]
    approaches = list(all_results.keys())
    aucs = [all_results[a][2] for a in approaches]
    colors = ['steelblue', 'seagreen', 'coral']
    bars = ax.bar(approaches, aucs, color=colors[:len(approaches)])
    ax.set_ylabel('ROC-AUC', fontsize=12)
    ax.set_title('Isolation Forest Variants Comparison', fontsize=14)
    ax.set_ylim(0, 1)
    for bar, auc in zip(bars, aucs):
        ax.annotate(f'{auc:.3f}', xy=(bar.get_x() + bar.get_width()/2, auc),
                   xytext=(0, 3), textcoords='offset points', ha='center', fontsize=12)
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig('model_evaluation_isolation_forest.png', dpi=150, bbox_inches='tight')
    print("\n📊 Saved plots to model_evaluation_isolation_forest.png")


def main():
    print("""
╔══════════════════════════════════════════════════════════════════════╗
║       CS2 Anti-Cheat: ISOLATION FOREST (Anomaly Detection)           ║
╠══════════════════════════════════════════════════════════════════════╣
║  Approach: Detect cheaters as statistical anomalies                  ║
║  Method: Unsupervised outlier detection                              ║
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
    
    # Train
    model, y_proba, roc_auc, scaler, all_results = train_isolation_forest(
        X_train, y_train, X_test, y_test
    )
    
    # Find optimal threshold
    threshold, results_df = find_optimal_threshold(y_test, y_proba, target_fpr=0.10)
    
    # Evaluate at optimal threshold
    metrics = evaluate_at_threshold(y_test, y_proba, threshold)
    metrics['roc_auc'] = roc_auc
    metrics['threshold'] = threshold
    
    # Print results
    print("\n" + "="*70)
    print(f"FINAL EVALUATION (Threshold: {threshold:.2f})")
    print("="*70)
    
    y_pred = (y_proba >= threshold).astype(int)
    print("\n" + classification_report(y_test, y_pred, target_names=['Legitimate', 'Cheater']))
    
    # Plot
    plot_results(y_test, y_proba, results_df, metrics, all_results)
    
    # Save model
    joblib.dump({
        'model': model,
        'scaler': scaler,
        'threshold': threshold,
        'features': features
    }, 'cs2_isolation_forest_model.joblib')
    print("\n✅ Saved model to cs2_isolation_forest_model.joblib")
    
    # Summary
    print(f"""
╔══════════════════════════════════════════════════════════════════════╗
║                   ISOLATION FOREST RESULTS                           ║
╠══════════════════════════════════════════════════════════════════════╣
║  ROC-AUC:             {roc_auc:.3f}                                           ║
║  Optimal Threshold:   {threshold:.2f}                                            ║
║  Cheaters caught:     {metrics['tp']:>3}/{metrics['tp']+metrics['fn']:<3} ({metrics['recall']*100:.1f}%)                             ║
║  False positives:     {metrics['fp']:>3}/{metrics['fp']+metrics['tn']:<3} ({metrics['fpr']*100:.1f}%)                              ║
║  Precision:           {metrics['precision']*100:.1f}%                                           ║
║  F1 Score:            {metrics['f1']:.3f}                                           ║
╚══════════════════════════════════════════════════════════════════════╝
    """)
    
    # Analysis
    print("\n📝 ANALYSIS:")
    if roc_auc < 0.75:
        print("   ⚠️  Low ROC-AUC suggests cheaters don't appear as clear anomalies.")
        print("   → Cheater statistics overlap significantly with legitimate players.")
        print("   → Supervised methods (XGBoost, Ensemble) are more effective for this data.")
    else:
        print("   ✅ Reasonable anomaly detection performance.")
        print("   → Some cheaters exhibit unusual statistical patterns.")


if __name__ == "__main__":
    main()