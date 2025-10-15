import os
import joblib
import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, Any, Tuple, List, Optional

"""Service for loading model and making predictions."""

MODEL_PATH = '/Users/aaron_green/Desktop/gameDay_Guru/app/models/nfl_predictor.pkl'
FEATURES_FILE = '/Users/aaron_green/Desktop/gameDay_Guru/app/data/final_features.csv'

class NFLPredictor:
    """
    NFL Game Prediction Service
    """
    def __init__(self, model_path: str = MODEL_PATH):
        """
        Initialize the predictor by loading the trained model and team stats.
        """
        print(f"Loading model from {model_path}...")
        
        # Load model package
        self.model_data = joblib.load(model_path)
        
        # Extract components from model data
        self.model = self.model_data['model']
        
        # Try to get feature columns under different possible keys
        self.feature_columns = None
        for key in ['feature_columns', 'features', 'feature_cols']:
            if key in self.model_data:
                self.feature_columns = self.model_data[key]
                break
                
        # If still None, try model attributes
        if self.feature_columns is None and hasattr(self.model, 'feature_names_in_'):
            self.feature_columns = self.model.feature_names_in_.tolist()
            
        # Check if model uses a scaler
        self.scaler = self.model_data.get('scaler')
        
        # Initialize team_stats to None first
        self.team_stats = None
        
        # Load team statistics from features file (Option 1)
        try:
            self.team_stats = self._load_team_stats()
        except Exception as e:
            print(f"Warning: Could not load team stats: {e}")
            self.team_stats = pd.DataFrame()  # Initialize as empty DataFrame
        
        print(f"Model loaded successfully. Type: {type(self.model).__name__}")
        print(f"Model uses {len(self.feature_columns) if self.feature_columns else 0} features")

    def _load_team_stats(self) -> pd.DataFrame:
        """Extract latest team stats from final_features.csv"""
        print(f"Loading team stats from {FEATURES_FILE}...")
        
        try:
            # Load the full features dataset
            df = pd.read_csv(FEATURES_FILE)
            
            print(f"Loaded features with shape: {df.shape}")
            
            # Sort by Season, WeekNum to get latest games
            if 'Season' in df.columns and 'WeekNum' in df.columns:
                df = df.sort_values(['Season', 'WeekNum'])
            
            # Extract home team stats (columns starting with Home_)
            home_cols = [col for col in df.columns if col.startswith('Home_') and 
                        col not in ['Home_Team', 'Home_Score', 'Home_Season', 'Home_WeekNum']]
            
            if not home_cols:
                print("Warning: No Home_ columns found in features file")
                return pd.DataFrame()
                
            # Create home team stats dataframe
            home_stats = df[['Season', 'WeekNum', 'HomeTeam'] + home_cols].copy()
            # Rename columns to remove Home_ prefix
            home_stats.columns = ['Season', 'WeekNum', 'Team'] + [col.replace('Home_', '') for col in home_cols]
            
            # Extract away team stats (columns starting with Away_)  
            away_cols = [col for col in df.columns if col.startswith('Away_') and
                        col not in ['Away_Team', 'Away_Score', 'Away_Season', 'Away_WeekNum']]
                        
            # Create away team stats dataframe
            away_stats = df[['Season', 'WeekNum', 'AwayTeam'] + away_cols].copy()
            # Rename columns to remove Away_ prefix
            away_stats.columns = ['Season', 'WeekNum', 'Team'] + [col.replace('Away_', '') for col in away_cols]
            
            # Combine home and away stats
            all_stats = pd.concat([home_stats, away_stats])
            
            # Get latest stats for each team
            latest_stats = all_stats.sort_values(['Season', 'WeekNum']).groupby('Team').last().reset_index()
            
            print(f"Extracted stats for {len(latest_stats)} teams")
            
            return latest_stats
            
        except Exception as e:
            print(f"Error loading team stats: {e}")
            import traceback
            traceback.print_exc()
            return pd.DataFrame()

    def _get_team_stats(self, team: str, is_home: bool) -> Dict[str, float]:
        """
        Get the latest statistics for a given team.
        """
        # Check if team_stats exists and is not empty
        if self.team_stats is None or self.team_stats.empty:
            print(f"Warning: No team stats available for {team}")
            return {}
        
        # Find the stats for this team
        team_data = self.team_stats[self.team_stats['Team'] == team]
        
        if team_data.empty:
            print(f"Warning: No stats found for team {team}")
            # Show available teams
            available_teams = self.team_stats['Team'].unique().tolist()
            print(f"Available teams: {available_teams[:5]}...")
            return {}
        
        # Get the team's stats
        stats = team_data.iloc[0].to_dict()
        
        # Create feature names based on home/away status
        prefix = "Home_" if is_home else "Away_"
        
        # Add prefix to each stat
        prefixed_stats = {}
        for key, value in stats.items():
            # Skip metadata columns
            if key in ['Team', 'Season', 'WeekNum']:
                continue
            # Create properly prefixed feature name
            prefixed_stats[f"{prefix}{key}"] = value
        
        return prefixed_stats

    def _extract_features(self, home_team: str, away_team: str, 
                         week: int = None, season: int = None) -> pd.DataFrame:
        """
        Extract features for a matchup.
        """
        # Start with basic game context
        features = {
            'Season': season or datetime.now().year,
            'Week': week or 1,
            'WeekNum': week or 1,
            'HomeTeam': home_team,
            'AwayTeam': away_team,
            'Home_Team': home_team,  # Alternative column name
            'Away_Team': away_team,  # Alternative column name
        }
        
        # Add default values for seeding (if not available, use neutral values)
        features['HomeSeeding'] = 0
        features['AwaySeeding'] = 0
        
        # Add default value for PointDiff (neutral - no expectation)
        features['PointDiff'] = 0
        
        # Get team-specific statistics
        home_stats = self._get_team_stats(home_team, is_home=True)
        away_stats = self._get_team_stats(away_team, is_home=False)
        
        # Combine all features
        features.update(home_stats)
        features.update(away_stats)
        
        # Convert to DataFrame
        df = pd.DataFrame([features])
        
        # If no feature_columns defined, return what we have
        if not self.feature_columns:
            print("Warning: No feature columns defined.")
            return df
        
        # Ensure we only include columns used by the model in correct order
        model_features = []
        missing_features = []
        
        for col in self.feature_columns:
            if col in df.columns:
                model_features.append(df[col])
            else:
                # If missing, add zeros
                missing_features.append(col)
                model_features.append(pd.Series(0, index=df.index))
        
        if missing_features and len(missing_features) < 10:  # Only show if not too many
            print(f"Warning: Missing {len(missing_features)} features: {missing_features}")
        elif missing_features:
            print(f"Warning: Missing {len(missing_features)} features, using 0")
        
        # Combine into final feature DataFrame
        X = pd.concat(model_features, axis=1)
        X.columns = self.feature_columns
        
        return X
    
    def predict(self, home_team: str, away_team: str, 
                week: int = None, season: int = None) -> Dict[str, Any]:
        """
        Predict the outcome of a game.
        """
        try:
            # Extract features
            X = self._extract_features(home_team, away_team, week, season)
            
            # Apply scaling if needed
            if self.scaler is not None:
                X_scaled = self.scaler.transform(X)
            else:
                X_scaled = X
            
            # Get predicted probabilities
            try:
                probs = self.model.predict_proba(X_scaled)[0]
                home_win_prob = probs[1]
            except Exception as e:
                print(f"Could not get probabilities: {e}")
                prediction = self.model.predict(X_scaled)[0]
                home_win_prob = float(prediction)
            
            # Create result
            result = {
                'home_team': home_team,
                'away_team': away_team,
                'home_win_probability': round(float(home_win_prob), 3),
                'away_win_probability': round(float(1 - home_win_prob), 3),
                'predicted_winner': home_team if home_win_prob > 0.5 else away_team,
                'confidence': round(float(max(home_win_prob, 1 - home_win_prob)), 3)
            }
            
            return result
            
        except Exception as e:
            print(f"Error during prediction: {e}")
            import traceback
            traceback.print_exc()
            raise

def get_predictor() -> NFLPredictor:
    """Factory function to create predictor instance."""
    return NFLPredictor()

def predict_game(home_team: str, away_team: str, 
                week: int = None, season: int = None) -> Dict[str, Any]:
    """Simple function to predict a game."""
    predictor = get_predictor()
    return predictor.predict(home_team, away_team, week, season)

if __name__ == "__main__":
    result = predict_game("Chiefs", "Bills")
    print("\nPrediction Result:")
    print(f"Matchup: {result['home_team']} (Home) vs {result['away_team']} (Away)")
    print(f"Predicted Winner: {result['predicted_winner']}")
    print(f"Home Win Probability: {result['home_win_probability']:.1%}")
    print(f"Away Win Probability: {result['away_win_probability']:.1%}")
    print(f"Confidence: {result['confidence']:.1%}")