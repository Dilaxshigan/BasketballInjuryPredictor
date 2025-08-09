from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
import pandas as pd
import joblib


def train_models(df):
    """Train and evaluate models using only EWMA-ACWR and basic features"""
    # Feature selection - only using ACWR and position
    features = ['acwr']

    # Add position features if they exist
    for pos in ['pos_Forward', 'pos_Guard']:
        if pos in df.columns:
            features.append(pos)

    # Add injury history if available
    if 'injury_history' in df.columns:
        features.append('injury_history')

    target = 'injury_occurred'

    X = df[features]
    y = df[target]

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y)

    # Logistic Regression
    lr = LogisticRegression(max_iter=1000)
    lr.fit(X_train, y_train)

    # Random Forest
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)

    # Evaluate
    print("Logistic Regression:")
    print(classification_report(y_test, lr.predict(X_test)))

    print("\nRandom Forest:")
    print(classification_report(y_test, rf.predict(X_test)))

    # Save models
    joblib.dump(lr, 'models/logistic_regression.pkl')
    joblib.dump(rf, 'models/random_forest.pkl')

    return lr, rf