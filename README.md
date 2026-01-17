# CS2 Anti-Cheat Detection System

A machine learning approach to detect cheaters in Counter-Strike 2 using player statistics from the Steam API.

## 📊 Project Overview

This project evaluates **4 different machine learning approaches** for cheat detection:

| Method | ROC-AUC | Recall @10% FPR | Status |
|--------|---------|-----------------|--------|
| XGBoost | **0.814** | 52.4% | ✅ Best |
| Ensemble (XGB+RF+LGBM) | 0.809 | 52.4% | ✅ Runner-up |
| Bayesian (Calibrated NB) | 0.688 | ~0% | ⚠️ Poor |
| Isolation Forest | 0.546 | 12.7% | ❌ Failed |

## 📁 Project Structure

```
cs2-anticheat/
│
├── 📊 Data
│   ├── cs2_engineered_dataset.csv    # Final dataset (4,260 players, 317 cheaters)
│   └── nouveaux_joueurs.csv          # Original 20k Steam IDs
│
├── 🤖 Training Scripts
│   ├── train_model_v3_fixed.py       # XGBoost trainer
│   ├── train_ensemble.py             # Ensemble trainer (XGB+RF+LGBM)
│   ├── train_isolation_forest.py     # Isolation Forest trainer
│   ├── train_bayesian.py             # Bayesian methods trainer
│   └── compare_all_methods.py        # All methods comparison
│
├── 🔧 Data Processing
│   ├── collect_cheaters.py           # Collect VAC-banned player IDs
│   ├── enrich_existing_dataset.py    # Enrich IDs with Steam API stats
│   ├── engineer_features.py          # Feature engineering
│   └── merge_datasets.py             # Merge cheater + legit datasets
│
├── 💾 Saved Models
│   ├── cs2_model_v3_fixed.joblib     # XGBoost model
│   ├── cs2_ensemble_model.joblib     # Ensemble model
│   ├── cs2_isolation_forest_model.joblib
│   └── cs2_bayesian_model.joblib
│
└── 📈 Visualizations
    ├── model_evaluation_v3_fixed.png
    ├── model_evaluation_ensemble.png
    ├── model_evaluation_isolation_forest.png
    ├── model_evaluation_bayesian.png
    └── methods_comparison.png
```

## 🚀 Quick Start

### Prerequisites

```bash
pip install pandas numpy scikit-learn xgboost lightgbm imbalanced-learn matplotlib seaborn joblib tqdm requests
```

### Run Training

```bash
# Train all models
python train_model_v3_fixed.py      # XGBoost
python train_ensemble.py            # Ensemble
python train_isolation_forest.py    # Isolation Forest
python train_bayesian.py            # Bayesian

# Compare all methods
python compare_all_methods.py
```

### Use Trained Model

```python
import joblib
import pandas as pd

# Load model
model_data = joblib.load('cs2_model_v3_fixed.joblib')
model = model_data['model']
threshold = model_data['threshold']
features = model_data['features']

# Predict on new player
player_stats = pd.DataFrame([{...}])  # Player statistics
proba = model.predict_proba(player_stats[features])[:, 1]
is_cheater = proba >= threshold
```

## 📊 Dataset

| Metric | Value |
|--------|-------|
| Total Players | 4,260 |
| Cheaters (VAC Banned) | 317 (7.4%) |
| Legitimate Players | 3,943 (92.6%) |
| Features | 74 |
| Data Source | Steam Web API |

### Feature Categories

1. **Performance Metrics** (10 features)
   - K/D ratio, win ratio, headshot ratio, accuracy, etc.

2. **Weapon Accuracies** (29 features)
   - Per-weapon accuracy (AK-47, M4A1, AWP, etc.)

3. **Account Information** (5 features)
   - Games owned, account age, profile visibility

4. **Engineered Features** (19 features)
   - Skill-per-hour, HS-accuracy ratio, weapon consistency
   - Aimbot score, smurf score, overall suspicion

## 🔬 Methodology

### Data Collection
1. Collected 20,000 Steam IDs via friend-network crawling
2. Identified 984 VAC-banned players using multi-strategy approach
3. Enriched with full statistics from Steam API
4. Merged with legitimate players, removed duplicates

### Feature Engineering
- Created ratio-based features (skill vs experience)
- Weapon consistency metrics
- Account age and ownership patterns
- Composite suspicion scores

### Model Training
- SMOTE oversampling for class imbalance
- 80/20 train/test split with stratification
- Threshold optimization for target FPR

## 📈 Key Findings

1. **Supervised methods outperform unsupervised** - XGBoost (0.814 AUC) vs Isolation Forest (0.546 AUC)

2. **Cheaters don't appear as statistical anomalies** - Their aggregate stats overlap significantly with legitimate players

3. **Trade-off between recall and false positives** - At 10% FPR, we catch ~52% of cheaters

4. **Best features**: MVP per round, total accuracy, games owned, weapon accuracies

## 📝 Citation

If you use this work, please cite:

```
@misc{cs2anticheat2026,
  author = {Mouad Berqi},
  title = {Machine Learning Approaches for Cheat Detection in Counter-Strike 2},
  year = {2026},
  publisher = {GitHub},
  url = {https://github.com/username/cs2-anticheat}
}
```

## ⚠️ Limitations

- Aggregate statistics hide sophisticated cheating
- VAC bans may be for games other than CS2
- ~76% of Steam profiles are private (limited data)
- Temporal/match-level data would improve detection

## 📄 License

MIT License - See LICENSE file for details.