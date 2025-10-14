import pandas as pd
import joblib 
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

#load data 
df = pd.read_csv('/Users/aaron_green/Desktop/gameDay_Guru/app/data/final_features.csv')
model_data = joblib.load('/Users/aaron_green/Desktop/gameDay_Guru/app/models/nfl_predictor.pkl')

#print column names to spot leakage
print("All columns in the dataset:")
print(df.columns.tolist())

#check the features your model uses
feature_cols = model_data.get('features_columns', [])
print("\nFeature columns used in the model:", feature_cols)

#Debug: print what keys are actually in model_data
print("\nKeys in model_data:", list(model_data.keys()))

#look for suspiciosu features
suspicious_terms = ['score', 'win', 'loss', 'point_diff', 'total_points']
"""
These terms are often indicative of target leakage in sports prediction models.
They directly or indirectly reveal the outcome of the game, which the model should not have access to during training.
"""
suspicious_features = [col for col in feature_cols if any(term in col.lower() for term in suspicious_terms)]
print("\nSuspicious features that may cause leakage:", suspicious_features)

exclude_columns = ['HomeWin', 'AwayWin', 'HomeScore', 'AwayScore', 'season', 'week', 'WeekNum', 'Date', 'Day', 'GameStatus',
                   'HomeTeam', 'AwayTeam', 'HomeRecord', 'AwayRecord']

safe_features = [col for col in feature_cols if col not in suspicious_features and col not in exclude_columns]
print("\nSafe features:", safe_features)

numeric_features = []
for col in safe_features:
    try:
        float(df[col].iloc[0])
        numeric_features.append(col)
    except ValueError:
        print(f"Dropping non-numeric feature: {col}")

print("\nRemaining Numeric safe features:", len(numeric_features))
print("Numeric safe features:", numeric_features)

#Split data chronologically to mimic real-world scenario
train_size = int(len(df) * 0.8)
X_train = df[numeric_features].iloc[:train_size]
X_test = df[numeric_features].iloc[train_size:]
y_train = df['HomeWin'].iloc[:train_size]
y_test = df['HomeWin'].iloc[train_size:]
"""
Train a simple model to see if leakage features improve performance
If the model performs significantly better with the suspicious features, it indicates leakage."""

#training model with only safe features
safe_model = RandomForestClassifier(n_estimators=100, random_state=42)
safe_model.fit(X_train, y_train)
safe_preds = safe_model.predict(X_test)
safe_accuracy = accuracy_score(y_test, safe_preds)

print(f"\nModel accuracy with safe features: {safe_accuracy:.4f}")
print(f"Previous accuracy with all features: 0.9881 (from training script)")
print(f"Baseline (home team always wins) accuracy: {(y_test == 1).mean():.4f}")
"""
If the safe model accuracy is close to the previous accuracy, it suggests no significant leakage.
If the safe model accuracy drops significantly, it indicates that the removed features were leaking target information."""