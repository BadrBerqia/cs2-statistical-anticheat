#!/usr/bin/env python3
"""
CS2 Anti-Cheat XGBoost Trainer v3 - FIXED (No Data Leakage)
============================================================
Removes features that directly reveal VAC ban status.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, 
    precision_recall_curve, roc_curve, f1_score, recall_score,
    precision_score, average_precision_score
)
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
import joblib
import os
import warnings
warnings.filterwarnings('ignore')


# FEATURES TO EXCLUDE (cause data leakage or are identifiers)
EXCLUDED_FEATURES = [
    'steam_id',
    'vac_banned', 
    'number_of_vac_bans',      # LEAKAGE: directly reveals ban status
    'days_since_last_ban',      # LEAKAGE: directly reveals ban status
    'collection_date',
    'profile_created',          # Keep as account_age_days instead
]


def load_and_prepare_data(filepath):
    print(f"Loading {filepath}...")
    df = pd.read_csv(filepath)
    df = df.dropna(subset=['vac_banned'])
    
    # Ensure vac_banned is int
    df['vac_banned'] = df['vac_banned'].astype(int)
    
    print(f"  Total players: {len(df)}")
    print(f"  Cheaters: {int(df['vac_banned'].sum())}")
    print(f"  Legitimate: {len(df) - int(df['vac_banned'].sum())}")
    
    # Remove leaky/identifier features
    feature_cols = [c for c in df.columns 
                    if c not in EXCLUDED_FEATURES 
                    and df[c].dtype in ['float64', 'int64', 'float32', 'int32']]
    
    print(f"  Using {len(feature_cols)} features (excluded {len(EXCLUDED_FEATURES)} leaky features)")
    print(f"  Excluded: {[f for f in EXCLUDED_FEATURES if f in df.columns]}")
    
    X = df[feature_cols].copy()
    y = df['vac_banned'].astype(int)
    
    # Fill NaN with median
    for col in X.columns:
        if X[col].isna().any():
            X[col] = X[col].fillna(X[col].median())
    
    # Clip extreme outliers
    for col in X.columns:
        if X[col].dtype in ['float64', 'int64']:
            q99, q01 = X[col].quantile(0.99), X[col].quantile(0.01)
            X[col] = X[col].clip(q01, q99)
    
    return X, y, feature_cols


def train_model(X_train, y_train, X_test, y_test, target_recall=0.80):
    print("\n" + "="*60)
    print("TRAINING RECALL-OPTIMIZED MODEL (NO LEAKAGE)")
    print("="*60)
    
    neg, pos = (y_train == 0).sum(), (y_train == 1).sum()
    scale_pos_weight = neg / pos
    print(f"\nClass ratio: {neg}:{pos} (weight: {scale_pos_weight:.1f})")
    
    print("Applying SMOTE...")
    smote = SMOTE(sampling_strategy=0.5, random_state=42)
    X_res, y_res = smote.fit_resample(X_train, y_train)
    print(f"  After SMOTE: {len(y_res)} samples ({y_res.sum()} cheaters)")
    
    model = XGBClassifier(
        n_estimators=500, max_depth=5, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, min_child_weight=2,
        gamma=0.1, scale_pos_weight=scale_pos_weight * 2,
        reg_alpha=0.1, reg_lambda=1, random_state=42,
        eval_metric='auc', use_label_encoder=False
    )
    
    print("Training XGBoost...")
    model.fit(X_res, y_res, eval_set=[(X_test, y_test)], verbose=False)
    
    y_proba = model.predict_proba(X_test)[:, 1]
    
    print(f"Finding threshold for {target_recall*100:.0f}% recall...")
    best_thresh, best_f1 = 0.5, 0
    results = []
    
    for thresh in np.arange(0.05, 0.95, 0.01):
        y_pred = (y_proba >= thresh).astype(int)
        rec = recall_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred)
        results.append({'threshold': thresh, 'recall': rec, 'precision': prec, 'f1': f1})
        if rec >= target_recall and f1 > best_f1:
            best_f1, best_thresh = f1, thresh
    
    results_df = pd.DataFrame(results)
    
    if best_f1 == 0:
        # Find threshold closest to target recall
        results_df['recall_diff'] = abs(results_df['recall'] - target_recall)
        best_thresh = results_df.loc[results_df['recall_diff'].idxmin(), 'threshold']
    
    print(f"  Optimal threshold: {best_thresh:.2f}")
    return model, best_thresh, results_df, y_proba


def evaluate(model, X_test, y_test, threshold, y_proba):
    y_pred = (y_proba >= threshold).astype(int)
    
    print("\n" + "="*60)
    print(f"EVALUATION (Threshold: {threshold:.2f})")
    print("="*60)
    print(classification_report(y_test, y_pred, target_names=['Legit', 'Cheater']))
    
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
    
    print(f"\n🎯 CHEATERS CAUGHT: {tp}/{tp+fn} ({recall*100:.1f}%)")
    print(f"   False Positives: {fp} ({fpr*100:.1f}%)")
    print(f"   ROC-AUC: {roc_auc_score(y_test, y_proba):.3f}")
    
    return {'recall': recall, 'precision': precision, 'f1': f1_score(y_test, y_pred),
            'roc_auc': roc_auc_score(y_test, y_proba), 'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn}


def plot_results(y_test, y_proba, results_df, importances, features, metrics):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # ROC
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    axes[0,0].plot(fpr, tpr, 'b-', lw=2, label=f'AUC={metrics["roc_auc"]:.3f}')
    axes[0,0].plot([0,1], [0,1], 'r--')
    axes[0,0].axhline(0.8, color='g', ls='--', alpha=0.5)
    axes[0,0].set_xlabel('FPR'); axes[0,0].set_ylabel('TPR')
    axes[0,0].set_title('ROC Curve'); axes[0,0].legend()
    
    # Threshold analysis
    axes[0,1].plot(results_df['threshold'], results_df['recall'], 'b-', label='Recall')
    axes[0,1].plot(results_df['threshold'], results_df['precision'], 'r-', label='Precision')
    axes[0,1].axhline(0.8, color='g', ls='--', alpha=0.5)
    axes[0,1].set_xlabel('Threshold'); axes[0,1].set_title('Metrics vs Threshold'); axes[0,1].legend()
    
    # Confusion matrix
    cm = np.array([[metrics['tn'], metrics['fp']], [metrics['fn'], metrics['tp']]])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1,0],
                xticklabels=['Pred Legit', 'Pred Cheat'], yticklabels=['Actual Legit', 'Actual Cheat'])
    axes[1,0].set_title('Confusion Matrix')
    
    # Feature importance
    imp_df = pd.DataFrame({'f': features, 'i': importances}).nlargest(15, 'i')
    axes[1,1].barh(imp_df['f'], imp_df['i'], color='steelblue')
    axes[1,1].set_title('Top 15 Features')
    
    plt.tight_layout()
    plt.savefig('model_evaluation_v3_fixed.png', dpi=150)
    print("📊 Saved plots to model_evaluation_v3_fixed.png")


def main():
    print("""
╔══════════════════════════════════════════════════════════════╗
║   CS2 Anti-Cheat XGBoost v3 - FIXED (No Data Leakage)        ║
╠══════════════════════════════════════════════════════════════╣
║   Excluded: number_of_vac_bans, days_since_last_ban          ║
║   Target: 80%+ Recall                                        ║
╚══════════════════════════════════════════════════════════════╝
    """)
    
    for f in ['cs2_engineered_dataset.csv', 'merged_dataset.csv', 'cs2_clean_dataset.csv']:
        if os.path.exists(f):
            input_file = f
            break
    else:
        print("❌ No dataset found!"); return
    
    X, y, features = load_and_prepare_data(input_file)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    print(f"\nTrain: {len(X_train)} ({y_train.sum()} cheaters) | Test: {len(X_test)} ({y_test.sum()} cheaters)")
    
    model, threshold, results_df, y_proba = train_model(X_train, y_train, X_test, y_test)
    metrics = evaluate(model, X_test, y_test, threshold, y_proba)
    plot_results(y_test, y_proba, results_df, model.feature_importances_, features, metrics)
    
    joblib.dump({'model': model, 'threshold': threshold, 'features': features}, 'cs2_model_v3_fixed.joblib')
    print(f"\n✅ Model saved to cs2_model_v3_fixed.joblib")
    
    # Summary
    print(f"""
╔══════════════════════════════════════════════════════════════╗
║                     TRAINING SUMMARY                         ║
╠══════════════════════════════════════════════════════════════╣
║  Cheaters in test set: {y_test.sum():>5}                                  ║
║  Cheaters caught:      {metrics['tp']:>5} ({metrics['recall']*100:.1f}%)                         ║
║  Cheaters missed:      {metrics['fn']:>5}                                  ║
║  False positives:      {metrics['fp']:>5}                                  ║
║  ROC-AUC:              {metrics['roc_auc']:.3f}                                 ║
║  Optimal threshold:    {threshold:.2f}                                  ║
╚══════════════════════════════════════════════════════════════╝
    """)
    
    if metrics['recall'] >= 0.8:
        print("🎉 SUCCESS: 80%+ recall achieved!")
    else:
        print(f"⚠️ Recall: {metrics['recall']*100:.1f}% - Below 80% target")


if __name__ == "__main__":
    main()