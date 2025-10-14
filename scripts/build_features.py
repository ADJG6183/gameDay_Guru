import pandas as pd
import numpy as np
from datetime import datetime
import warnings
warnings.filterwarnings("ignore")

input_file = "/Users/aaron_green/Desktop/gameDay_Guru/app/data/2017-2025_scores.csv"

def clean_nfl_data(input_file, output_file='cleaned_nfl_data.csv'):
    # Load the dataset
    print("Loading data from file:", input_file)
    
    df = pd.read_csv(input_file)

    print(f"Initial dataset: {len(df)} rows, {len(df.columns)} columns")

    #filter out preseason games 
    print("Filtering out preseason games...")
    # The Week column contains strings like "1", "2", "Preseason Week 1", etc.
    # Keep only rows where 'Week' does not contain 'Preseason'
    df = df[~df['Week'].str.contains('Preseason', na=False)]
    print(f"After filtering preseason games: {len(df)} rows")

    #convert data types 
    print("Converting data types...")
    df['Date'] = pd.to_datetime(df['Date'], format='%m/%d', errors='coerce')  # Date not date
    df['HomeScore'] = pd.to_numeric(df['HomeScore'], errors='coerce')  # HomeScore not home_score
    df['AwayScore'] = pd.to_numeric(df['AwayScore'], errors='coerce')  # AwayScore not away_score
    df['HomeTeam'] = df['HomeTeam'].astype(str)  # HomeTeam not home_team
    df['AwayTeam'] = df['AwayTeam'].astype(str)  # AwayTeam not away_team

    df['WeekNum'] = df['Week'].str.extract('(\d+)').astype(float)  # Extract week number from Week column
    

    print("Data types after conversion:")
    print(df.dtypes)

    # Handle missing values
    print("Remove the missing values...")
    # Only drop rows missing critical score fields (avoid dropping on other optional columns)
    df = df.dropna(subset=['HomeScore', 'AwayScore'])
    # Debug: show remaining shape and a few rows/columns to help diagnose empty outputs
    print(f"After dropping rows with missing scores: {len(df)} rows")
    print("Columns:", df.columns.tolist())
    print("Sample rows:\n", df.head(5))
    print(f"After removing missing values: {len(df)} rows")

    #Additional feature engineering
    print("Adding additional features...")
    df['TotalPoints'] = df['HomeScore'] + df['AwayScore']
    df['PointDiff'] = abs(df['HomeScore'] - df['AwayScore'])
    df['HomeWin'] = (df['HomeScore'] > df['AwayScore']).astype(int)

    # Save the cleaned data
    df.to_csv(output_file, index=False)
    print("Cleaned data saved to:", output_file)

    return df

def create_team_features(df):
    """
    create rolling team statistics
    """

    print("Creating rolling team statistics...")

    df_sorted = df.sort_values(['Season', 'WeekNum', 'Date']).copy()
    team_features = []

    teams = pd.concat([df_sorted['HomeTeam'], df_sorted['AwayTeam']]).unique()

    # Home games
    for team in teams:
        print(f"Processing team: {team}")  # Debug output
        
        home_games = df_sorted[df_sorted['HomeTeam'] == team].copy()
        home_games['Team'] = team
        home_games['OppScore'] = home_games['AwayScore']
        home_games['TeamScore'] = home_games['HomeScore']
        home_games['Win'] = home_games["HomeWin"]
        home_games['IsHome'] = 1  # FIX: Add missing column

        # Away games
        away_games = df_sorted[df_sorted['AwayTeam'] == team].copy()
        away_games['Team'] = team
        away_games['OppScore'] = away_games['HomeScore']
        away_games['TeamScore'] = away_games['AwayScore']
        away_games['Win'] = 1 - away_games["HomeWin"]  # FIX: Calculate from HomeWin
        away_games['IsHome'] = 0  # FIX: Add missing column

        # Check if we have any games for this team
        if len(home_games) == 0 and len(away_games) == 0:
            print(f"No games found for team: {team}")
            continue

        # Combine home and away games
        team_games = pd.concat([
            home_games[['Season', 'WeekNum', 'Date', 'Team', 'TeamScore', 'OppScore', 'Win', 'IsHome']],
            away_games[['Season', 'WeekNum', 'Date', 'Team', 'TeamScore', 'OppScore', 'Win', 'IsHome']]
        ]).sort_values(['Season', 'WeekNum', 'Date'])
        
        # Skip if no games after concat
        if len(team_games) == 0:
            continue
        
        # Rolling features (last 5 games)
        team_games['PPG_L5'] = team_games['TeamScore'].rolling(window=5, min_periods=1).mean().shift(1)
        team_games['PAPG_L5'] = team_games['OppScore'].rolling(window=5, min_periods=1).mean().shift(1)
        team_games['WinRate_L5'] = team_games['Win'].rolling(window=5, min_periods=1).mean().shift(1)

        team_features.append(team_games)

    # FIX: Return the concatenated team features
    if len(team_features) == 0:
        print("No team features created!")
        return pd.DataFrame()
    
    return pd.concat(team_features, ignore_index=True)

def main():
    input_file = "/Users/aaron_green/Desktop/gameDay_Guru/app/data/2017-2025_scores.csv"
    
    cleaned_data = clean_nfl_data(input_file, output_file='cleaned_nfl_data.csv')
    team_features = create_team_features(cleaned_data)
    
    if team_features.empty:
        print("No team features created. Exiting.")
        return
    
    # Merge HOME team features
    final_df = cleaned_data.merge(
        team_features.add_prefix('Home_'),
        left_on=['Season', 'WeekNum', 'HomeTeam'],
        right_on=['Home_Season', 'Home_WeekNum', 'Home_Team'],
        how='left'
    )
    
    # Merge AWAY team features
    final_df = final_df.merge(
        team_features.add_prefix('Away_'),
        left_on=['Season', 'WeekNum', 'AwayTeam'],
        right_on=['Away_Season', 'Away_WeekNum', 'Away_Team'],
        how='left'
    )
    
    # Clean up duplicate columns
    cols_to_drop = [col for col in final_df.columns if col.startswith(('Home_Season', 'Home_WeekNum', 'Away_Season', 'Away_WeekNum'))]
    final_df = final_df.drop(columns=cols_to_drop)
    
    final_df.to_csv('/Users/aaron_green/Desktop/gameDay_Guru/app/data/final_features.csv', index=False)
    print("Features dataset saved with shape:", final_df.shape)

    print(final_df)
   
if __name__ == "__main__":
    main()