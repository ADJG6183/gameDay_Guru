import os 
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

MODELS_DIR = '/Users/aaron_green/Desktop/gameDay_Guru/app/models'
FEATURES_FILE = '/Users/aaron_green/Desktop/gameDay_Guru/app/data/final_features.csv'
os.makedirs(MODELS_DIR, exist_ok=True)

def load_features(path=FEATURES_FILE):
    print(f"Loading features from: {path}")
    df = pd.read_csv(path)
    print("Features loaded with shape:", df.shape)
    return df

def prepare_data(df):
    #target
    y = df['HomeWin'].astype(int)

    #exclude non-feature columns
    exclude = ['Season', 'Week', 'WeekNum', 'GameStatus', 'Day', 'Date',
               'AwayTeam', 'HomeTeam', 'AwayRecord', 'HomeRecord',
               'AwayScore', 'HomeScore', 'AwayWin', 'HomeWin']
    feature_cols = [c for c in df.columns if c not in exclude]
    X = df[feature_cols].copy()

    #numeric conversion and missing value handling
    X = X.apply(pd.to_numeric, errors='coerce')
    X = X.fillna(X.mean()).fillna(0)

    print("Prepared X shape:", X.shape, "y distribution:\n", y.value_counts().to_dict())
    return X, y, feature_cols

def chronological_split(X, y, train_frac=0.8):
    #keep chronological order: first 80% train, last 20% test
    n = len(X)
    split = int(n * train_frac )
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]
    print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")
    return X_train, X_test, y_train, y_test

def train_and_evaluate(X_train, X_test, y_train, y_test):
    #scale features
    #what it does: standardizes features by removing the mean and scaling to unit variance
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    #models to try
    models = {
        'logistic': LogisticRegression(max_iter=1000),
        'random_forest': RandomForestClassifier(n_estimators=200, random_state=42),
        'gbm': GradientBoostingClassifier(n_estimators=200, learning_rate=0.1, random_state=42)
    }

    results = {}
    for name, model in models.items():
        if name == 'logistic':
            model.fit(X_train_scaled, y_train)
            preds = model.predict(X_test_scaled)
        else:
            model.fit(X_train, y_train)
            preds = model.predict(X_test)

        acc = accuracy_score(y_test, preds)
        results[name] = {'model' : model, 'accuracy': acc}
        print(f"\nModel: {name} Accuracy: {acc:.4f}")
        print(classification_report(y_test, preds, zero_division=0))
        print("Confusion Matrix:\n", confusion_matrix(y_test, preds))

    return results, scaler

def save_best_model(results, scaler, feature_cols):
    #save best model based on accuracy
    #what it does in depth: identifies the model with the highest accuracy from the results dictionary, 
    # retrieves the corresponding model, scaler, and feature columns, and saves them to disk using joblib for future use.
    best_name = max(results.keys(), key=lambda k: results[k]['accuracy'])
    best_model = results[best_name]['model']
    out = {
        'model': best_model,
        'scaler': scaler,
        'features_columns': feature_cols,
        'model_name': best_name,
        'accuracy': results[best_name]['accuracy']
    }
    #what this code does : saves the best model and its associated components to a file using joblib
    out_path = os.path.join(MODELS_DIR, "nfl_predictor.pkl")
    joblib.dump(out, out_path)
    print(f"Best model and components saved to: {out_path}")
    return out_path

def main():
    df = load_features()
    X, y, feature_cols = prepare_data(df)
    X_train, X_test, y_train, y_test = chronological_split(X, y)
    results, scaler = train_and_evaluate(X_train, X_test, y_train, y_test)
    save_best_model(results, scaler, feature_cols)


if __name__ == "__main__":
    main()
