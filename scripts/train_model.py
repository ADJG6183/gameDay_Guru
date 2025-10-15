import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import os

def load_features(filepath):
    """Load the processed features."""
    df = pd.read_csv(filepath)
    print(f"Loaded features with shape: {df.shape}")
    return df

def prepare_data(df):
    """Prepare data for training by selecting features and target."""
    
    # Define columns to EXCLUDE (non-predictive or leaky features)
    exclude = [
        # Metadata columns
        'Season', 'Week', 'WeekNum', 'GameStatus', 'Day', 'Date',
        'AwayTeam', 'HomeTeam', 'AwayRecord', 'HomeRecord',
        
        # Target variables
        'HomeWin', 'AwayWin',
        
        # LEAKY FEATURES - these reveal the outcome!
        'HomeScore', 'AwayScore', 'TotalPoints', 'PointDiff',
        
        # Team identity columns from merges
        'Home_Opponent', 'Away_Opponent',
        'Home_TeamScore', 'Away_TeamScore',
        'Home_OppScore', 'Away_OppScore',
        'Home_Win', 'Away_Win',
        'Home_IsHome', 'Away_IsHome'
    ]
    
    # Select features (all columns except excluded ones)
    feature_cols = [col for col in df.columns if col not in exclude]
    
    print(f"\nUsing {len(feature_cols)} features for training")
    print(f"Sample features: {feature_cols[:10]}")
    
    # Separate features and target
    X = df[feature_cols]
    y = df['HomeWin']
    
    return X, y, feature_cols

def train_models(X, y):
    """Train multiple models and return the best one."""
    
    # Split data chronologically (80/20 split)
    # This is important for time-series data like sports
    split_idx = int(len(X) * 0.8)
    X_train = X.iloc[:split_idx]
    X_test = X.iloc[split_idx:]
    y_train = y.iloc[:split_idx]
    y_test = y.iloc[split_idx:]
    
    print(f"\nTraining set: {len(X_train)} samples")
    print(f"Test set: {len(X_test)} samples")
    print(f"Home team wins in test set: {y_test.mean():.1%}")
    
    models = {}
    
    # 1. Random Forest (no scaling needed)
    print("\n" + "="*50)
    print("Training Random Forest...")
    rf_model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        min_samples_split=20,
        random_state=42,
        n_jobs=-1
    )
    rf_model.fit(X_train, y_train)
    rf_pred = rf_model.predict(X_test)
    rf_accuracy = accuracy_score(y_test, rf_pred)
    print(f"Random Forest Accuracy: {rf_accuracy:.4f}")
    models['random_forest'] = {
        'model': rf_model,
        'accuracy': rf_accuracy,
        'scaler': None
    }
    
    # 2. Logistic Regression (needs scaling)
    print("\n" + "="*50)
    print("Training Logistic Regression...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    lr_model = LogisticRegression(
        max_iter=1000,
        random_state=42
    )
    lr_model.fit(X_train_scaled, y_train)
    lr_pred = lr_model.predict(X_test_scaled)
    lr_accuracy = accuracy_score(y_test, lr_pred)
    print(f"Logistic Regression Accuracy: {lr_accuracy:.4f}")
    models['logistic_regression'] = {
        'model': lr_model,
        'accuracy': lr_accuracy,
        'scaler': scaler
    }
    
    # Choose best model
    best_model_name = max(models, key=lambda k: models[k]['accuracy'])
    best_model_data = models[best_model_name]
    
    print("\n" + "="*50)
    print(f"Best Model: {best_model_name}")
    print(f"Best Accuracy: {best_model_data['accuracy']:.4f}")
    
    # Detailed evaluation of best model
    if best_model_data['scaler']:
        best_pred = best_model_data['model'].predict(X_test_scaled)
    else:
        best_pred = best_model_data['model'].predict(X_test)
    
    print("\nClassification Report:")
    print(classification_report(y_test, best_pred, target_names=['Away Win', 'Home Win']))
    
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, best_pred))
    
    return best_model_data['model'], best_model_data['scaler'], best_model_name

def save_model(model, scaler, feature_columns, model_name, accuracy):
    """Save the trained model and related data."""
    model_dir = '/Users/aaron_green/Desktop/gameDay_Guru/app/models'
    os.makedirs(model_dir, exist_ok=True)
    
    model_path = os.path.join(model_dir, 'nfl_predictor.pkl')
    
    model_data = {
        'model': model,
        'scaler': scaler,
        'feature_columns': feature_columns,
        'model_name': model_name,
        'accuracy': accuracy
    }
    
    joblib.dump(model_data, model_path)
    print(f"\nModel saved to: {model_path}")

def main():
    # Load features
    data_path = '/Users/aaron_green/Desktop/gameDay_Guru/app/data/final_features.csv'
    df = load_features(data_path)
    
    # Prepare data
    X, y, feature_cols = prepare_data(df)
    
    # Train models
    model, scaler, model_name = train_models(X, y)
    
    # Calculate final accuracy for saving
    if scaler:
        X_scaled = scaler.transform(X)
        final_accuracy = accuracy_score(y, model.predict(X_scaled))
    else:
        final_accuracy = accuracy_score(y, model.predict(X))
    
    # Save model
    save_model(model, scaler, feature_cols, model_name, final_accuracy)
    
    print("\n" + "="*50)
    print("Training complete!")
    print(f"Expected accuracy range: 60-70% (realistic for NFL predictions)")
    print(f"Actual accuracy: {final_accuracy:.1%}")

if __name__ == "__main__":
    main()
