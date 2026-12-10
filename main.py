import pandas as pd
import time

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# ALGORITHMS
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

# VISUALIZATION
import matplotlib.pyplot as plt
import seaborn as sns
df = pd.read_csv('balanced_2000_dataset.csv')
print(df.head())





label_encoder = LabelEncoder()

df['population_density'] = label_encoder.fit_transform(
    df['population_density']
)

df['severity'] = label_encoder.fit_transform(
    df['severity']
)



X = df[['rainfall_mm',
        'flood_level',
        'temperature',
        'humidity',
        'population_density',
        'casualties',
        'response_time_hours',
        'aid_amount_usd']]

y = df['severity']



X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

def evaluate_model(model, name):

    print("\n===================================")
    print(name)
    print("===================================")

    start = time.time()

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    end = time.time()

    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test,
        y_pred,
        average='weighted'
    )

    recall = recall_score(
        y_test,
        y_pred,
        average='weighted'
    )

    f1 = f1_score(
        y_test,
        y_pred,
        average='weighted'
    )

    latency = end - start

    print("Accuracy:", accuracy)

    print("Precision:", precision)

    print("Recall:", recall)

    print("F1 Score:", f1)

    print("Latency:", latency, "seconds")

    print("\nClassification Report:")

    print(classification_report(y_test, y_pred))

    cm = confusion_matrix(y_test, y_pred)

    print("\nConfusion Matrix:")

    print(cm)

    # HEATMAP
    plt.figure(figsize=(5,4))

    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues'
    )

    plt.title(f'{name} Confusion Matrix')

    plt.xlabel('Predicted')

    plt.ylabel('Actual')

    plt.show()

    return accuracy


# LOGISTIC REGRESSION

log_model = LogisticRegression(max_iter=1000)

log_accuracy = evaluate_model(
    log_model,
    "LOGISTIC REGRESSION"
)


# DECISION TREE
dt_model = DecisionTreeClassifier()

dt_accuracy = evaluate_model(
    dt_model,
    "DECISION TREE"
)


# RANDOM FOREST
rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf_accuracy = evaluate_model(
    rf_model,
    "RANDOM FOREST"
)


# XGBOOST
xgb_model = XGBClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=5,
    random_state=42
)

xgb_accuracy = evaluate_model(
    xgb_model,
    "XGBOOST"
)

# FINAL COMPARISON GRAPH


algorithms = [
    'Logistic Regression',
    'Decision Tree',
    'Random Forest',
    'XGBoost'
]

accuracies = [
    log_accuracy,
    dt_accuracy,
    rf_accuracy,
    xgb_accuracy
]

plt.figure(figsize=(10,5))

plt.bar(algorithms, accuracies)

plt.ylim(0,1)

plt.ylabel('Accuracy')

plt.title('Algorithm Accuracy Comparison')

plt.show()