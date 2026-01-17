#!/usr/bin/env python3
"""
CS2 Anti-Cheat Ensemble Model
==============================
Combines multiple models to reduce false positives while maintaining recall.

Models:
1. XGBoost - gradient boosting
2. Random Forest - bagging
3. LightGBM - fast gradient boosting

Ensemble Strategy: Soft Voting with threshold optimization
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    precision_recall_curve, roc_curve, f1_score, recall_score,
    precision_score
)
from imblearn.over_sampling import SMOTE, ADASYN
from imblearn.combine import SMOTETomek
from xgboost import XGBClassifier
import joblib
import warnings
warnings.filterwarnings('ignore')

# Try to import LightGBM
try:
    from lightgbm import LGBMClassifier
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False
    print("⚠️ LightGBM not installed. Run: pip install lightgbm")

# Features to exclude (data leakage)
EXCLUDED_FEATURES = [
    'steam_id', 'vac_banned', 'number_of_vac_bans', 
    'days_since_last_ban', 'collection_date', 'profile_created'
]


def load_data(filepath='cs2_engineered_dataset.csv'):
    """Load and prepare dataset."""
    print(f"Loading {filepath}...")
    df = pd.read_csv(filepath)
    df['vac_banned'] = df['vac_banned'].astype(int)
    
    print(f"  Total: {len(df)} | Cheaters: {df['vac_banned'].sum()} | Legit: {len(df) - df['vac_banned'].sum()}")
    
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
    
    print(f"  Features: {len(feature_cols)}")
    return X, y, feature_cols


def create_models(scale_pos_weight):
    """Create individual models for ensemble."""
    
    models = {}
    
    # XGBoost
    models['xgb'] = XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=3,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        eval_metric='auc',
        use_label_encoder=False
    )
    
    # Random Forest
    models['rf'] = RandomForestClassifier(
        n_estimators=300,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )
    
    # LightGBM (if available)
    if HAS_LGBM:
        models['lgbm'] = LGBMClassifier(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            random_state=42,
            verbose=-1
        )
    
    return models


def train_ensemble(X_train, y_train, X_test, y_test):
    """Train ensemble model."""
    
    print("\n" + "="*70)
    print("TRAINING ENSEMBLE MODEL")
    print("="*70)
    
    # Class weight
    neg, pos = (y_train == 0).sum(), (y_train == 1).sum()
    scale_pos_weight = neg / pos
    print(f"\nClass ratio: {neg}:{pos} (weight: {scale_pos_weight:.1f})")
    
    # Apply SMOTETomek (SMOTE + Tomek links removal for cleaner boundaries)
    print("Applying SMOTETomek resampling...")
    try:
        resampler = SMOTETomek(sampling_strategy=0.4, random_state=42)
        X_res, y_res = resampler.fit_resample(X_train, y_train)
    except:
        # Fallback to regular SMOTE
        print("  Falling back to SMOTE...")
        resampler = SMOTE(sampling_strategy=0.4, random_state=42)
        X_res, y_res = resampler.fit_resample(X_train, y_train)
    
    print(f"  After resampling: {len(y_res)} samples ({y_res.sum()} cheaters)")
    
    # Create models
    models = create_models(scale_pos_weight)
    
    # Train individual models and get predictions
    print("\nTraining individual models...")
    individual_probas = {}
    
    for name, model in models.items():
        print(f"  Training {name.upper()}...", end=" ")
        model.fit(X_res, y_res)
        proba = model.predict_proba(X_test)[:, 1]
        individual_probas[name] = proba
        auc = roc_auc_score(y_test, proba)
        print(f"ROC-AUC: {auc:.3f}")
    
    # Ensemble: Average probabilities (soft voting)
    print("\nCombining models (soft voting)...")
    ensemble_proba = np.mean(list(individual_probas.values()), axis=0)
    ensemble_auc = roc_auc_score(y_test, ensemble_proba)
    print(f"  Ensemble ROC-AUC: {ensemble_auc:.3f}")
    
    return models, individual_probas, ensemble_proba


def find_optimal_threshold(y_test, y_proba, target_fpr=0.10):
    """Find threshold that balances recall and FPR."""
    
    print("\n" + "="*70)
    print("THRESHOLD OPTIMIZATION")
    print("="*70)
    
    results = []
    for thresh in np.arange(0.05, 0.60, 0.01):
        y_pred = (y_proba >= thresh).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
        
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
        f1 = f1_score(y_test, y_pred)
        
        results.append({
            'threshold': thresh, 'recall': recall, 'precision': precision,
            'fpr': fpr, 'f1': f1, 'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn
        })
    
    results_df = pd.DataFrame(results)
    
    # Print table
    print(f"\n{'Thresh':>7} | {'Recall':>7} | {'Precision':>9} | {'FPR':>7} | {'F1':>6} | {'TP':>4} | {'FP':>4}")
    print("-" * 65)
    for _, row in results_df[results_df['threshold'].isin([0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50])].iterrows():
        print(f"{row['threshold']:>7.2f} | {row['recall']*100:>6.1f}% | {row['precision']*100:>8.1f}% | {row['fpr']*100:>6.1f}% | {row['f1']:>6.3f} | {int(row['tp']):>4} | {int(row['fp']):>4}")
    
    # Find best threshold for target FPR
    acceptable = results_df[results_df['fpr'] <= target_fpr]
    if len(acceptable) > 0:
        best_idx = acceptable['recall'].idxmax()
        best = results_df.iloc[best_idx]
        print(f"\n✅ RECOMMENDED (FPR ≤ {target_fpr*100:.0f}%):")
    else:
        # Find best F1
        best_idx = results_df['f1'].idxmax()
        best = results_df.iloc[best_idx]
        print(f"\n✅ RECOMMENDED (Best F1):")
    
    print(f"   Threshold: {best['threshold']:.2f}")
    print(f"   Recall: {best['recall']*100:.1f}% ({int(best['tp'])}/{int(best['tp']+best['fn'])} cheaters)")
    print(f"   Precision: {best['precision']*100:.1f}%")
    print(f"   False Positive Rate: {best['fpr']*100:.1f}% ({int(best['fp'])} legit flagged)")
    print(f"   F1 Score: {best['f1']:.3f}")
    
    return best['threshold'], results_df


def evaluate_final(y_test, y_proba, threshold):
    """Final evaluation with chosen threshold."""
    
    y_pred = (y_proba >= threshold).astype(int)
    
    print("\n" + "="*70)
    print(f"FINAL EVALUATION (Threshold: {threshold:.2f})")
    print("="*70)
    
    print("\n" + classification_report(y_test, y_pred, target_names=['Legitimate', 'Cheater']))
    
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    
    return {
        'recall': tp / (tp + fn),
        'precision': tp / (tp + fp) if (tp + fp) > 0 else 0,
        'fpr': fp / (fp + tn),
        'f1': f1_score(y_test, y_pred),
        'roc_auc': roc_auc_score(y_test, y_proba),
        'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn
    }


def plot_results(y_test, ensemble_proba, individual_probas, results_df, metrics, features, models):
    """Create visualization."""
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    
    # 1. ROC Curves comparison
    ax = axes[0, 0]
    for name, proba in individual_probas.items():
        fpr, tpr, _ = roc_curve(y_test, proba)
        auc = roc_auc_score(y_test, proba)
        ax.plot(fpr, tpr, label=f'{name.upper()} (AUC={auc:.3f})', alpha=0.7)
    
    fpr, tpr, _ = roc_curve(y_test, ensemble_proba)
    ax.plot(fpr, tpr, 'k-', lw=2, label=f'ENSEMBLE (AUC={metrics["roc_auc"]:.3f})')
    ax.plot([0, 1], [0, 1], 'r--', alpha=0.5)
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('ROC Curves - Model Comparison')
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)
    
    # 2. Precision-Recall curve
    ax = axes[0, 1]
    precision, recall, _ = precision_recall_curve(y_test, ensemble_proba)
    ax.plot(recall, precision, 'b-', lw=2)
    ax.axhline(y=0.5, color='r', ls='--', alpha=0.5, label='50% precision')
    ax.set_xlabel('Recall')
    ax.set_ylabel('Precision')
    ax.set_title('Precision-Recall Curve')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 3. Threshold analysis
    ax = axes[0, 2]
    ax.plot(results_df['threshold'], results_df['recall'], 'b-', lw=2, label='Recall')
    ax.plot(results_df['threshold'], results_df['precision'], 'g-', lw=2, label='Precision')
    ax.plot(results_df['threshold'], results_df['fpr'], 'r-', lw=2, label='FPR')
    ax.axhline(y=0.10, color='r', ls='--', alpha=0.3, label='10% FPR target')
    ax.set_xlabel('Threshold')
    ax.set_ylabel('Score')
    ax.set_title('Metrics vs Threshold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 4. Confusion Matrix
    ax = axes[1, 0]
    cm = np.array([[metrics['tn'], metrics['fp']], [metrics['fn'], metrics['tp']]])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['Pred Legit', 'Pred Cheater'],
                yticklabels=['Actual Legit', 'Actual Cheater'])
    ax.set_title('Confusion Matrix')
    
    # 5. Feature Importance (from XGBoost)
    ax = axes[1, 1]
    if 'xgb' in models:
        imp = models['xgb'].feature_importances_
        imp_df = pd.DataFrame({'f': features, 'i': imp}).nlargest(15, 'i')
        ax.barh(imp_df['f'], imp_df['i'], color='steelblue')
        ax.set_xlabel('Importance')
        ax.set_title('Top 15 Features (XGBoost)')
    
    # 6. Score distribution
    ax = axes[1, 2]
    legit_scores = ensemble_proba[y_test == 0]
    cheat_scores = ensemble_proba[y_test == 1]
    ax.hist(legit_scores, bins=40, alpha=0.6, label='Legitimate', color='green', density=True)
    ax.hist(cheat_scores, bins=40, alpha=0.6, label='Cheaters', color='red', density=True)
    ax.axvline(x=0.20, color='black', ls='--', lw=2, label='Threshold')
    ax.set_xlabel('Cheat Probability')
    ax.set_ylabel('Density')
    ax.set_title('Score Distribution')
    ax.legend()
    
    plt.tight_layout()
    plt.savefig('model_evaluation_ensemble.png', dpi=150)
    print("\n📊 Saved plots to model_evaluation_ensemble.png")


def main():
    print("""
╔══════════════════════════════════════════════════════════════════════╗
║           CS2 Anti-Cheat ENSEMBLE Model                              ║
╠══════════════════════════════════════════════════════════════════════╣
║  Models: XGBoost + Random Forest + LightGBM                          ║
║  Strategy: Soft Voting + Threshold Optimization                      ║
║  Goal: Reduce False Positives while maintaining Recall               ║
╚══════════════════════════════════════════════════════════════════════╝
    """)
    
    # Load data
    X, y, features = load_data()
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\nTrain: {len(X_train)} ({y_train.sum()} cheaters) | Test: {len(X_test)} ({y_test.sum()} cheaters)")
    
    # Train ensemble
    models, individual_probas, ensemble_proba = train_ensemble(X_train, y_train, X_test, y_test)
    
    # Find optimal threshold (target: <10% FPR)
    threshold, results_df = find_optimal_threshold(y_test, ensemble_proba, target_fpr=0.10)
    
    # Final evaluation
    metrics = evaluate_final(y_test, ensemble_proba, threshold)
    
    # Plot
    plot_results(y_test, ensemble_proba, individual_probas, results_df, metrics, features, models)
    
    # Save
    joblib.dump({
        'models': models,
        'threshold': threshold,
        'features': features,
        'ensemble_type': 'soft_voting'
    }, 'cs2_ensemble_model.joblib')
    print("\n✅ Saved ensemble model to cs2_ensemble_model.joblib")
    
    # Summary
    print(f"""
╔══════════════════════════════════════════════════════════════════════╗
║                        FINAL RESULTS                                 ║
╠══════════════════════════════════════════════════════════════════════╣
║  Cheaters caught:     {metrics['tp']:>4}/{metrics['tp']+metrics['fn']:<4} ({metrics['recall']*100:.1f}%)                            ║
║  False positives:     {metrics['fp']:>4}/{metrics['fp']+metrics['tn']:<4} ({metrics['fpr']*100:.1f}%)                             ║
║  Precision:           {metrics['precision']*100:.1f}%                                            ║
║  ROC-AUC:             {metrics['roc_auc']:.3f}                                            ║
║  Optimal threshold:   {threshold:.2f}                                             ║
╚══════════════════════════════════════════════════════════════════════╝
    """)


if __name__ == "__main__":
    main()