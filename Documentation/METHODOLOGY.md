# Methodology: Machine Learning for CS2 Cheat Detection

## 1. Introduction

This document details the methodology used to develop and evaluate machine learning models for detecting cheaters in Counter-Strike 2 (CS2) using aggregate player statistics from the Steam Web API.

## 2. Data Collection

### 2.1 Initial Data Gathering

**Source**: Steam Web API  
**Initial Dataset**: 20,000 Steam IDs collected via friend-network crawling

```
Starting point: Seed players from CS2 community
Method: Breadth-first friend network traversal
Result: 20,000 unique Steam IDs
```

### 2.2 VAC Ban Verification

Using Steam's `GetPlayerBans` API endpoint:
- 412 players identified as VAC-banned in initial dataset
- Additional cheater collection performed to increase sample size

### 2.3 Cheater Augmentation Strategy

To address class imbalance, we implemented a multi-strategy cheater collection system:

| Strategy | Method | Yield |
|----------|--------|-------|
| Friend Network | Crawl friends of known cheaters | 501 cheaters |
| Random Scan | Check random Steam IDs for VAC bans | 27 cheaters |
| Sequential Scan | Scan recent account ID ranges | 19 cheaters |
| **Total Collected** | | **984 unique cheaters** |

**Key Insight**: Friend network crawling was 50x more efficient than random scanning, confirming that cheaters tend to associate with other cheaters.

### 2.4 Data Enrichment

Each player was enriched with full statistics via multiple API endpoints:

```python
API Endpoints Used:
- ISteamUser/GetPlayerBans/v1/          # VAC status
- ISteamUser/GetPlayerSummaries/v2/     # Profile info
- IPlayerService/GetOwnedGames/v1/      # Games owned
- ISteamUserStats/GetUserStatsForGame/v2/  # Game statistics
```

**Enrichment Results**:
- Total processed: 984 cheaters
- Full data collected: 585 (59.5%) - confirmed VAC banned
- With usable game stats (100+ kills): 317 cheaters

### 2.5 Final Dataset Composition

| Category | Count | Percentage |
|----------|-------|------------|
| Total Players | 4,260 | 100% |
| Cheaters (VAC Banned) | 317 | 7.4% |
| Legitimate Players | 3,943 | 92.6% |
| Class Ratio | 1:12.4 | - |

## 3. Feature Engineering

### 3.1 Raw Features (from Steam API)

**Performance Statistics** (15 features):
- `total_kills`, `total_deaths`, `total_time_played`
- `total_wins`, `total_rounds_played`
- `total_shots_fired`, `total_shots_hit`
- `total_kills_headshot`, `total_mvps`
- `total_matches_won`, `total_matches_played`
- `total_damage_done`, `total_money_earned`
- `total_planted_bombs`, `total_defused_bombs`

**Computed Ratios** (9 features):
- `kill_death_ratio` = kills / deaths
- `win_ratio` = wins / rounds_played
- `headshot_ratio` = headshot_kills / total_kills
- `total_accuracy` = shots_hit / shots_fired
- `wins_per_hour` = wins / playtime_hours
- `mvp_per_round` = mvps / rounds_played
- `kills_per_round` = kills / rounds_played
- `damage_per_round` = damage / rounds_played
- `headshots_per_round` = headshot_kills / rounds_played

**Weapon Accuracies** (29 features):
- Individual accuracy for each weapon (AK-47, M4A1, AWP, etc.)
- Calculated as: hits_weapon / shots_weapon

**Account Information** (3 features):
- `games_owned` - number of games in library
- `profile_created` - Unix timestamp of account creation
- `profile_public` - visibility status (0/1)

### 3.2 Engineered Features (19 additional)

**Skill vs Experience Anomalies**:
```python
skill_per_hour = kd_ratio / (hours_played + 1)
winrate_per_hour = win_ratio / (hours_played + 1) * 100
```

**Aimbot Detection Features**:
```python
hs_accuracy_ratio = headshot_ratio / (total_accuracy + 0.01)
hs_anomaly = abs(headshot_ratio - 0.45)  # Distance from normal
suspicious_hs = 1 if headshot_ratio > 0.60 else 0
```

**Weapon Skill Distribution**:
```python
weapon_accuracy_std = std(all_weapon_accuracies)
weapon_accuracy_mean = mean(all_weapon_accuracies)
weapon_consistency = weapon_accuracy_std / (weapon_accuracy_mean + 0.01)
weapons_mastered = count(weapon_accuracy > 0.20)
awp_rifle_ratio = accuracy_awp / mean(accuracy_ak47, accuracy_m4a1)
```

**Account Age Features**:
```python
account_age_days = (now - profile_created) / 86400
new_account = 1 if account_age_days < 365 else 0
skill_age_ratio = kd_ratio / (account_age_days / 365 + 0.1)
few_games = 1 if games_owned < 5 else 0
skill_games_ratio = kd_ratio / (games_owned + 1)
```

**Composite Suspicion Scores**:
```python
aimbot_score = suspicious_hs + (hs_accuracy_ratio > 3)
smurf_score = new_account + few_games + (skill_per_hour > 0.5)
overall_suspicion = weighted_sum(aimbot_score, smurf_score, weapon_consistency)
```

### 3.3 Feature Selection

**Excluded Features** (to prevent data leakage):
- `steam_id` - identifier only
- `vac_banned` - target variable
- `number_of_vac_bans` - directly reveals label
- `days_since_last_ban` - directly reveals label
- `profile_created` - replaced by `account_age_days`

**Final Feature Count**: 74 features

## 4. Data Preprocessing

### 4.1 Missing Value Handling
```python
# Fill missing values with column median
for col in X.columns:
    X[col] = X[col].fillna(X[col].median())
```

### 4.2 Outlier Clipping
```python
# Clip to 1st and 99th percentiles
for col in X.columns:
    q01, q99 = X[col].quantile([0.01, 0.99])
    X[col] = X[col].clip(q01, q99)
```

### 4.3 Class Imbalance Handling

**SMOTE (Synthetic Minority Over-sampling Technique)**:
```python
smote = SMOTE(sampling_strategy=0.5, random_state=42)
X_resampled, y_resampled = smote.fit_resample(X_train, y_train)

# Before: 3,154 legitimate, 254 cheaters
# After:  3,154 legitimate, 1,577 cheaters
```

### 4.4 Train/Test Split
```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
# Train: 3,408 samples (254 cheaters)
# Test:  852 samples (63 cheaters)
```

## 5. Model Architectures

### 5.1 XGBoost (Gradient Boosting)

```python
XGBClassifier(
    n_estimators=300,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=3,
    scale_pos_weight=12.4 * 2,  # Extra weight on minority class
    random_state=42
)
```

### 5.2 Ensemble (Soft Voting)

```python
Models combined:
1. XGBoost (same as above)
2. Random Forest (n_estimators=300, max_depth=10, class_weight='balanced')
3. LightGBM (n_estimators=300, max_depth=5, scale_pos_weight=12.4)

Ensemble: Average of probability predictions
```

### 5.3 Isolation Forest (Anomaly Detection)

```python
IsolationForest(
    n_estimators=300,
    contamination=0.08,
    max_samples=256,
    random_state=42
)

Approach: Semi-supervised (trained on legitimate players only)
```

### 5.4 Bayesian Classification

```python
Methods tested:
1. Gaussian Naive Bayes
2. Calibrated GNB (Platt Scaling)
3. Calibrated GNB (Isotonic Regression)
4. Gaussian Mixture Model (semi-supervised)
5. Bayesian Gaussian Mixture Model

Best performer: Calibrated NB with Platt Scaling
```

## 6. Evaluation Metrics

### 6.1 Primary Metrics

| Metric | Formula | Interpretation |
|--------|---------|----------------|
| ROC-AUC | Area under ROC curve | Overall discriminative ability |
| Recall | TP / (TP + FN) | % of cheaters caught |
| Precision | TP / (TP + FP) | % of flags that are correct |
| FPR | FP / (FP + TN) | % of legit players wrongly flagged |
| F1 Score | 2 * (P * R) / (P + R) | Harmonic mean of P and R |

### 6.2 Threshold Optimization

```python
# Find threshold for target FPR (10%)
for threshold in range(0.01, 0.99, 0.01):
    y_pred = (y_proba >= threshold)
    fpr = FP / (FP + TN)
    if fpr <= 0.10:
        # Use this threshold
```

## 7. Experimental Results

### 7.1 Summary Table

| Method | ROC-AUC | Recall | Precision | FPR | F1 |
|--------|---------|--------|-----------|-----|-----|
| XGBoost | **0.814** | 52.4% | 29.7% | 9.9% | 0.379 |
| Ensemble | 0.809 | 52.4% | 29.7% | 9.9% | 0.379 |
| Bayesian (Cal. NB) | 0.688 | ~0% | - | ~0% | 0.000 |
| Isolation Forest | 0.546 | 12.7% | 9.6% | 9.5% | 0.110 |

### 7.2 Key Observations

1. **Supervised > Unsupervised**: XGBoost (0.814) significantly outperforms Isolation Forest (0.546)

2. **Ensemble provides marginal benefit**: Similar performance to single XGBoost but more stable

3. **Anomaly detection fails**: Cheaters don't appear as statistical outliers

4. **Bayesian methods underperform**: Feature independence assumption likely violated

### 7.3 Feature Importance (XGBoost)

Top 10 most important features:
1. `mvp_per_round` (0.086)
2. `total_accuracy` (0.044)
3. `games_owned` (0.037)
4. `accuracy_fiveseven` (0.036)
5. `accuracy_ak47` (0.032)
6. `accuracy_aug` (0.031)
7. `accuracy_awp` (0.029)
8. `headshot_ratio` (0.028)
9. `weapon_consistency` (0.027)
10. `account_age_days` (0.025)

## 8. Limitations

1. **Aggregate Statistics**: Hide match-level cheating patterns
2. **VAC Label Noise**: Bans may be for other games
3. **Private Profiles**: ~76% of Steam profiles are private
4. **Temporal Data**: No access to match progression or timing data
5. **Sample Size**: Only 317 confirmed cheaters with full stats

## 9. Future Work

1. **Match-Level Analysis**: Parse demo files for temporal patterns
2. **Real-Time Detection**: Use Steam Game State Integration
3. **Deep Learning**: Neural networks for pattern recognition
4. **Larger Dataset**: Collect 1,000+ cheaters for better generalization

## 10. Reproducibility

All experiments use `random_state=42` for reproducibility.

```bash
# Environment
Python 3.10+
pandas==2.0+
scikit-learn==1.3+
xgboost==2.0+
lightgbm==4.0+
imbalanced-learn==0.11+
```