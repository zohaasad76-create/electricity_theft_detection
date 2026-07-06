# ⚡ PowerGuard — Electricity Theft Detection Using Machine Learning

**Detecting non-technical electricity losses in smart meter data with a Gradient Boosting classifier built entirely from scratch in NumPy.**

[![Python](https://img.shields.io/badge/Python-3.13-blue.svg)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/Core%20Model-NumPy%20Only-orange.svg)](https://numpy.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](#license)
[![Status](https://img.shields.io/badge/Status-Complete-brightgreen.svg)]()

---

## 📌 Overview

Electricity theft costs utility companies an estimated **$96 billion annually** worldwide, and in developing countries non-technical losses can account for **10–40% of total electricity distributed**. Traditional detection relies on manual field inspections — slow, expensive, and impossible to scale to millions of customers.

This project builds a complete, end-to-end machine learning pipeline that processes **four years of real minute-level smart meter data**, engineers behavioral and temporal features, injects realistic theft patterns for supervised learning, and trains five models to flag suspicious accounts — including a **Gradient Boosting classifier implemented entirely from scratch using only NumPy**, with no external ML library for the core algorithm.

**Result:** 98.61% accuracy, 85.71% recall, 90.00% F1 on completely unseen test data — catching 18 of 21 theft cases with only one false alarm.

---

## 🏆 Key Results

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---|---|---|---|---|
| Decision Tree | 96.53% | 78.95% | 71.43% | 75.00% | 0.9197 |
| Neural Network (LR) | 97.22% | 80.95% | 80.95% | 80.95% | 0.9861 |
| Random Forest | 98.26% | 100.00% | 76.19% | 86.49% | 0.9882 |
| Logistic Regression | 98.61% | 100.00% | 80.95% | 89.47% | 0.9909 |
| **Gradient Boosting (Scratch)** | **98.61%** | **94.74%** | **85.71%** | **90.00%** | **0.9904** |

> **Why recall matters most:** in theft detection, a missed theft (false negative) means a thief keeps stealing indefinitely, while a false alarm just costs one wasted inspection. The final model was selected for having the **best recall and F1** of all five — catching the most real theft cases while keeping false alarms to a minimum (just 1 out of 288 test windows).

**Final Confusion Matrix (unseen test data):** TP=18, FP=1, FN=3, TN=266

### Generalization — Train vs. Test F1 Gap

| Model | Train F1 | Test F1 | Gap |
|---|---|---|---|
| Decision Tree | 96.26% | 75.00% | 21.26% |
| Neural Network (LR) | 100.00% | 80.95% | 17.81% |
| Random Forest | 99.53% | 86.49% | 13.04% |
| Logistic Regression | 100.00% | 89.47% | 10.53% |
| **Gradient Boosting (Scratch)** | 100.00% | **90.00%** | **10.00%** |

Despite reaching perfect training scores, GB Scratch generalized best of all five models — evidence that sequential residual-fitting learns transferable patterns rather than memorizing training examples.

---

## 🧠 How It Works

```
RAW SMART METER DATA (2,075,259 minute-level readings, 2006–2010)
        │
        ▼
DATA CLEANING (clean.py)
  • Timestamp reconstruction & chronological sort
  • Time-aware interpolation for missing values
  • Negative value clipping
  • Iterative Z-score outlier removal
        │
        ▼
FEATURE ENGINEERING (feature.py)
  • Daily aggregation (mean, max, min, std, sum + peak/off-peak ratio)
  • 7-day sliding window construction
  • 10 engineered temporal/behavioral features
  • 437 features per window
        │
        ▼
THEFT PATTERN INJECTION
  • Pattern A — Spike Attack (meter bypass)
  • Pattern B — Blackout Attack (stopped meter)
  • Pattern C — Sub-meter Burst (hidden loads)
        │
        ▼
CLASS BALANCING — SMOTE (train data only)
        │
        ▼
MODEL TRAINING & EVALUATION (train.py, gb_model.py)
  5 models trained: Logistic Regression, Decision Tree,
  Random Forest, Neural Network, Gradient Boosting (from scratch)
        │
        ▼
FINAL MODEL: Gradient Boosting from Scratch
        │
        ▼
TESTING & RISK-BASED ALERT SYSTEM (testing.py)
```

---

## 📊 Dataset

Built on the [UCI Machine Learning Repository's Individual Household Electric Power Consumption Dataset](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption), collected from a single household in Sceaux, France.

| Property | Detail |
|---|---|
| Collection period | December 2006 – November 2010 (~4 years) |
| Granularity | 1 reading per minute |
| Total records | 2,075,259 |
| Missing values | 25,979 readings (1.25%) |
| Raw features | Global active/reactive power, voltage, global intensity, 3 sub-metering channels |

Since the source data represents a single honest household, theft labels were **synthetically injected** following established methodology from published theft-detection research (see [References](#-references)), producing a 7.2% theft rate before balancing.

---

## 🛠️ Feature Engineering Highlights

**Seven-day sliding window:** rather than scoring individual days, seven consecutive days are grouped into one sample — capturing temporal patterns a single-day snapshot would miss.

| Feature | Signal it Captures |
|---|---|
| `eng_rolling_avg_power` | Deviation from a household's normal baseline |
| `eng_trend_slope` | Sudden rising/falling trends indicating tampering |
| `eng_std_deviation` | Erratic consumption from active theft |
| `eng_max_deviation` | Single extreme day (spike attacks) |
| `eng_weekly_total` | Abnormally low totals (blackout attacks) |
| `eng_peak_offpeak_ratio` | Theft occurring at atypical hours |
| `eng_weekend_weekday_ratio` | Deviation from consistent legitimate usage patterns |

**Three robustness features** were added specifically to cut false positives from legitimate behavior changes:

| Feature | Prevents False Alarms From |
|---|---|
| `eng_recovery_ratio` | Vacations / short trips (compares first vs. last 3 days of the window) |
| `eng_consecutive_low` | Short trips vs. sustained theft (counts consecutive low-usage days) |
| `eng_stability_cv` | New appliance installations (coefficient of variation stabilizes after day one) |

**Final feature vector: 437 features per 7-day window.**

---

## 🚨 Alert System — Risk-Based Flagging

Rather than a binary theft/no-theft output, the final model assigns a **risk tier** based on predicted probability, so field investigators can prioritize:

| Risk Level | Probability Range | Meaning | Count (test set) |
|---|---|---|---|
| 🔴 Critical | > 80% | Investigate immediately | 15 |
| 🟠 High | 60–80% | Strong suspicion — schedule inspection | 4 |
| 🟡 Medium | < 60% | Low confidence — monitor only | 0 |

The absence of any Medium-risk flags shows that when the model raises an alarm, it does so with high confidence.

---

## 📁 Repository Structure

```
.
├── clean.py                    # Data cleaning & timestamp reconstruction
├── feature.py                  # Feature engineering (7-day windows, 437 features)
├── gb_model.py                 # Gradient Boosting classifier implemented from scratch (NumPy)
├── train.py                    # Trains and evaluates all 5 models
├── testing.py                  # Final evaluation + risk-based alert system
├── scaler.pkl                  # Fitted feature scaler
├── windows_index.csv           # Index mapping windows to source dates
├── X_train_smote.csv           # SMOTE-balanced training features
├── X_test.csv / y_test.csv     # Held-out test set (never used in training)
├── y_train_smote.csv           # SMOTE-balanced training labels
└── powerguard/                 # React + Vite frontend dashboard
```

---

## ⚙️ Setup & Usage

### Requirements
```bash
pip install numpy pandas scikit-learn matplotlib seaborn
```

### Run the pipeline
```bash
# 1. Clean the raw dataset
python clean.py

# 2. Engineer features (7-day windows, 437 features)
python feature.py

# 3. Train all five models
python train.py

# 4. Evaluate the final model and generate alerts
python testing.py
```

### Run the dashboard
```bash
cd powerguard
npm install
npm run dev
```

---

## 🧪 Experimental Setup

| Property | Value |
|---|---|
| Language | Python 3.13 |
| Core model library | **NumPy only** — Gradient Boosting written from scratch |
| Evaluation library | Scikit-learn (metrics only) |
| Train/test split | 80/20, stratified |
| Random seed | 42 (fully reproducible) |

**Gradient Boosting (final model) hyperparameters:**
`n_estimators=100`, `learning_rate=0.05`, `max_depth=3`, `lambda=1.0`, `scale_pos_weight=3.34`

---

## ⚠️ Limitations & Future Work

- **Whole-window absences** (e.g., a vacation spanning the full 7-day window) can't currently be distinguished from a blackout-style theft attack — a known limitation of window-based detection without customer history.
- The single recorded false alarm (72.59% theft probability) likely corresponds to an unusual but legitimate consumption event.

**Planned improvements:**
- Per-customer historical baselines instead of population-level comparisons
- External context (weather, public holidays) to reduce false positives
- Extending the window from 7 to 14 days to improve vacation-recovery detection
- Live smart meter API integration for real-time deployment

---

## 👥 Team

| Roll Number |
|---|
| BSCS24135 |
| BSCS24053 |
| BSCS24031 |
| BSCS24023 |

---

## 📚 References

- UCI Machine Learning Repository — *Individual Household Electric Power Consumption Dataset*. Hebrail, G. & Berard, A., EDF R&D, Clamart, France.
- Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). *SMOTE: Synthetic Minority Over-sampling Technique.* Journal of Artificial Intelligence Research, 16, 321-357.
- Chen, T., & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System.* ACM SIGKDD.
- Nagi, J., Yap, K. S., Tiong, S. K., Ahmed, S. K., & Mohamad, M. (2010). *Nontechnical Loss Detection for Metered Customers in Power Utility Using Support Vector Machines.* IEEE Transactions on Power Delivery.
- Zheng, Z., Yang, Y., Niu, X., Dai, H. N., & Zhou, Y. (2018). *Wide and Deep Convolutional Neural Networks for Electricity-Theft Detection to Secure Smart Grids.* IEEE Transactions on Industrial Electronics.

---

## 📄 License

This project is licensed under the MIT License — feel free to use, modify, and build on it with attribution.
