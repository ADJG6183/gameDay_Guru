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
    Class to load the model and make predictions.
    """
    # Initialize the model and load feature columns
    def __init__(self, model_path: str = MODEL_PATH):
        print("Loading model from:", model_path)
        self.model_data = joblib.load(model_path)
        self.model = self.model_data.get('model')

        self.feature_columns = None 
        for key in ['feature_columns', 'features', 'feature_cols']:
            if key in self.model_data:
                self.feature_columns = self.model_data[key]
                break
        
        #if still None try model attribute
        if self.feature_columns is None and hasattr(self.model, 'feature_names_in_'):
            self.feature_columns = self.model.feature_names_in_.tolist()
        
        #check if model uses a scaler for logistic regression\
        self.scaler = self.model_data.get('scaler')

        self.team_stats - self.load_team_stats()

        print(f"Model and features loaded successfully. Type: {type(self.model).__name__}")
        print(f"Model uses {len(self.feature_columns) if self.feature_columns else 0} features.")

    
    def load_team_stats(self) -> pd.DataFrame:
        """
        Load team statistics from the features CSV file.
        """
        print("Loading team stats from:", FEATURES_FILE)

        try: 

            #load full features dataset - this will help me debug feature issues
            df = pd.read_csv(FEATURES_FILE)
            print("Team stats loaded successfully. Shape:", df.shape)
            print("Sample Columns:", df.columns[:5].tolist())


            # Sort by Season and WeekNum if those columns exist
            if 'Season' in df.columns and 'WeekNum' in df.columns:
                df = df.sort_values(by=['Season', 'WeekNum'])

            home_cols = [col for col in df.columns if col.startswith('Home_') and col not in ['Home_Team', 'Home_Score', 'Home_Season', 'Home_WeekNum']]

            if not home_cols:
                print("No home team stats columns found.")
                print("Available columns:", df.columns.tolist()[:10], "...")
                return pd.DataFrame()
            
            #Creating the home stats dataframe
            home_stats = df[['Season', 'WeekNum', 'Home_Team'] + home_cols].copy()
            home_stats.columns = ['Season', 'WeekNum', 'Team'] + [col.replace('Home_', '') for col in home_cols]

            #extract away tema stats
            away_cols = [col for col in df.columns if col.startswith('Away_') and col not in ['Away_Team', 'Away_Score', 'Away_Season', 'Away_WeekNum']]

            away_stats = df[['Season', 'WeekNum', 'Away_Team'] + away_cols].copy()
            away_stats.columns = ['Season', 'WeekNum', 'Team'] + [col.replace('Away_', '') for col in away_cols]

            all_stats = pd.concat([home_stats, away_stats], ignore_index=True)

            #get latest stats for each team
            latest_stats = all_stats.sort_values(by=['Season', 'WeekNum']).groupby('Team').last().reset_index()

            print(f"Extracted stats for {len(latest_stats['Team'].unique())} teams.")
            return latest_stats
        
        except Exception as e: 
            print("Error loading team stats:", str(e))
            return pd.DataFrame()
        
    def _get_team_stats(self, team: str, is_home: bool) -> Dict[str, float]:
            
        if self.team_stats is None or self.team_stats.empty:
            print(f"Warning: Team stats DataFrame is empty for team {team}.")
            return {}

        # Retrieve the stats for the specified team
        team_data = self.team_stats[self.team_stats['Team'] == team]

        if team_data.empty:
            available_teams = self.team_stats['Team'].unique().tolist() if 'Team' in self.team_stats else []
            print(f"Available teams in stats: {available_teams}")       
            return {}
        
        #get the teams stats as a dictionary 
        stats = team_data.iloc[0].to_dict()

        #create features based on home/away statius
        prefix = 'Home_' if is_home else 'Away_'

        prefixed_stats = {}
        for key, value in stats.items():
            if key not in ['Team', 'Season', 'WeekNum']:
                continue #skip non-stat columns

            prefixed_stats[f"{prefix}{key}"] = value

        return prefixed_stats
    
    def _extract_features(self, home_team: str, away_team: str, week: int=None, season: int=None) -> pd.DataFrame:
        """
        Extract features for the given home and away teams.
        """
        features = {
            'Season': season if season is not None else datetime.now().year,    
            'WeekNum': week if week is not None else 1,  # Default to week 1 if not provided
        }

        #add team identity
        features['Home_Team'] = home_team
        features['Away_Team'] = away_team

        #get team specific stats
        home_stats = self._get_team_stats(home_team, True)
        away_stats = self._get_team_stats(away_team, False)

        # Combine the stats into the features dictionary
        features.update(home_stats)
        features.update(away_stats)

        # Convert to DataFrame
        feature_df = pd.DataFrame([features])

        if not self.feature_columns:
            print("Warning: Feature columns are not defined.")
            return                                                                                                                                                                                                                                                                                                                                                                       
        
        #Ensure we only include the features the model expects
        model_features = []
        missing_features = []

        for col in self.feature_columns:
            if col in feature_df.columns:
                model_features.append(col)
            else:
                missing_features.append(col)
                model_features.append(pd.Series([np.nan], name=col))  # Add missing feature with NaN value

        if missing_features:
            print(f"Warning: Missing features for model: {missing_features}")
            print("First few missing:", missing_features[:5])

        
        #combine into final dataframe
        X = pd.concat(model_features, axis=1)
        X.columns = self.feature_columns
        
          # Ensure correct column order                                                                                                                                                                      
        return X          

    def predict(self, home_team: str, away_team: str, week: int=None, season: int=None) -> Dict[str, Any]:
        """
        Make a prediction for the given home and away teams.
        """
        x = self._extract_features(home_team, away_team, week, season)

        if self.scaler is not None:
           X_scaled = self.scaler.transform(x)
        else:
           X_scaled = x

           #get preidcted peobabilities
           try:
                probs = self.model.predict_proba(X_scaled)[0]
                home_win_prob = probs[1]  # Assuming class '1' is home win

           except Exception as e:
                print(f"Could not get probabilities: {e}")
                # Fallback for models without probability
                prediction = self.model.predict(X_scaled)[0]
                home_win_prob = float(prediction)

                result = {
                    'home_team': home_team,
                    'away_team': away_team,
                    'home_win_probability': round(float(home_win_prob), 4),
                    'away_win_probability': round(1 - float(home_win_prob), 4),
                    'predicted_winner': home_team if home_win_prob >= 0.5 else away_team,
                    'confidence' : round(abs(home_win_prob - 0.5) * 2, 4),  # Confidence as distance from 0.5
                    'features_used': x.to_dict(orient='records')[0],
                }
            
        return result
    
    def get_predictor(self, home_team: str, away_team: str, week: int=None, season: int=None) -> Dict[str, Any]:                                                                                                                                                                       
        """
        Public method to get prediction with error handling.
        """
        try:
            return self.predict(home_team, away_team, week, season)
        except Exception as e:
            print(f"Error during prediction: {e}")
            return {
                'error': str(e),
                'home_team': home_team,
                'away_team': away_team,
                'home_win_probability': None,
                'away_win_probability': None,
                'predicted_winner': None,
                'confidence': None,
                'features_used': None,
            } 

def get_predictor() -> NFLPredictor:
        """
        Factory function to create and return a predictor instance.
        Useful for dependency injection in web frameworks.
        """
        return NFLPredictor()

# Simple helper function for one-off predictions
def predict_game(home_team: str, away_team: str, 
                 week: int = None, season: int = None) -> Dict[str, Any]:
    """
    Predict outcome of a game without managing predictor instance.
    
    Parameters:
        home_team: Name of home team
        away_team: Name of away team
        week: Week number (optional)
        season: Season year (optional)
        
    Returns:
        Dictionary with prediction results
    """
    predictor = get_predictor()
    return predictor.predict(home_team, away_team, week, season)