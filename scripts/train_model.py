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
