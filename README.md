# Disaster Severity Prediction

A machine learning project that classifies disaster events into **Low**, **Medium** or **High** severity and compares four classification algorithms.

## Dataset

- File: `balanced_2000_dataset.csv`
- 2,000 records, balanced across the three classes (Low: 667, Medium: 667, High: 666)
- Source: [describe where the data comes from, e.g. self-generated or public dataset link]

| Feature | Description |
|---|---|
| `rainfall_mm` | Rainfall in millimetres |
| `flood_level` | Flood level |
| `temperature` | Temperature |
| `humidity` | Humidity |
| `population_density` | Low / Medium / High (label encoded) |
| `casualties` | Number of casualties |
| `response_time_hours` | Emergency response time in hours |
| `aid_amount_usd` | Aid amount in USD |
| `severity` | Target: Low / Medium / High |

## Approach

1. Load the data with Pandas and label-encode `population_density` and `severity`.
2. Split into 80% training and 20% test data (`random_state=42`).
3. Train and evaluate four models: Logistic Regression, Decision Tree, Random Forest and XGBoost.
4. Report accuracy, weighted precision, recall and F1 score, a classification report and a confusion matrix heatmap for each model.
5. Plot an accuracy comparison chart across all models.

## Results

Evaluated on the 20% test split (400 records):

| Model | Accuracy |
|---|---|
| Logistic Regression | 84.5% |
| Decision Tree | 93.5% |
| Random Forest | 95.5% |
| XGBoost | 96.0% |

XGBoost gave the best accuracy. Results come from a single train-test split, so exact numbers may vary slightly with a different split.

## How to run

```bash
git clone https://github.com/sandhraragesh/disaster-severity-prediction.git
cd disaster-severity-prediction
pip install -r requirements.txt
python main.py
```

Confusion matrix plots and the final comparison chart open in separate windows.

## Limitations and future work

- `casualties`, `response_time_hours` and `aid_amount_usd` are partly outcomes of severity, so they may leak information about the target. Retraining with only environmental features (rainfall, flood level, temperature, humidity, population density) would give a more realistic estimate.
- `population_density` is label encoded alphabetically; an ordered mapping (Low < Medium < High) would be more appropriate.
- Add cross-validation and hyperparameter tuning for more reliable comparisons.

## Tech stack

Python, Pandas, Scikit-learn, XGBoost, Matplotlib, Seaborn
