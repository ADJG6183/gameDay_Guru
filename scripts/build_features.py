import pandas as pd
import numpy as np
import os

def load_data(filepath):
    """Load and perform initial cleaning of NFL game data."""
    df = pd.read_csv(filepath)
    print(f"Initial data shape: {df.shape}")
    
    # Filter out preseason games and incomplete games
    df = df[~df['Week'].str.contains('Preseason', na=False)]
    df = df[df['GameStatus'] == 'FINAL']
    
    # Convert data types
    df['Date'] = pd.to_datetime(df['Date'], format='%m/%d', errors='coerce')
    df['HomeScore'] = pd.to_numeric(df['HomeScore'], errors='coerce')
    df['AwayScore'] = pd.to_numeric(df['AwayScore'], errors='coerce')
    df['Season'] = pd.to_numeric(df['Season'], errors='coerce').astype('Int64')
    df['WeekNum'] = df['Week'].str.extract(r'(\d+)').astype(float)
    
    # Drop rows with missing critical values
    df = df.dropna(subset=['HomeScore', 'AwayScore', 'Season', 'WeekNum'])
    
    # Create target variable (HomeWin) - this is OK, it's what we're predicting
    df['HomeWin'] = (df['HomeScore'] > df['AwayScore']).astype(int)
    
    # DO NOT CREATE LEAKY FEATURES:
    # Don't create: TotalPoints, PointDiff, etc. - these reveal the outcome
    
    print(f"Cleaned data shape: {df.shape}")
    return df

def create_team_features(df):
    """Create rolling statistics for each team."""
    print("Creating team-level features...")
    
    df_sorted = df.sort_values(['Season', 'WeekNum', 'Date']).copy()
    team_features = []
    
    teams = pd.concat([df_sorted['HomeTeam'], df_sorted['AwayTeam']]).unique()
    
    for team in teams:
        # Process home games
        home_games = df_sorted[df_sorted['HomeTeam'] == team].copy()
        if not home_games.empty:
            home_games['Team'] = team
            home_games['Opponent'] = home_games['AwayTeam']
            home_games['TeamScore'] = home_games['HomeScore']
            home_games['OppScore'] = home_games['AwayScore']
            home_games['Win'] = home_games['HomeWin']
            home_games['IsHome'] = 1
        
        # Process away games
        away_games = df_sorted[df_sorted['AwayTeam'] == team].copy()
        if not away_games.empty:
            away_games['Team'] = team
            away_games['Opponent'] = away_games['HomeTeam']
            away_games['TeamScore'] = away_games['AwayScore']
            away_games['OppScore'] = away_games['HomeScore']
            away_games['Win'] = 1 - away_games['HomeWin']
            away_games['IsHome'] = 0
        
        if home_games.empty and away_games.empty:
            continue
        
        # Combine games
        team_cols = ['Season', 'WeekNum', 'Date', 'Team', 'Opponent', 
                     'TeamScore', 'OppScore', 'Win', 'IsHome']
        
        team_games = pd.concat(
            [home_games[team_cols] if not home_games.empty else pd.DataFrame(),
             away_games[team_cols] if not away_games.empty else pd.DataFrame()],
            ignore_index=True
        ).sort_values(['Season', 'WeekNum', 'Date'])
        
        if team_games.empty:
            continue
        
        # CRITICAL: Use .shift(1) to prevent leakage
        # This ensures we only use data from BEFORE the current game
        team_games['PPG_L5'] = team_games['TeamScore'].rolling(window=5, min_periods=1).mean().shift(1)
        team_games['PAPG_L5'] = team_games['OppScore'].rolling(window=5, min_periods=1).mean().shift(1)
        team_games['WinRate_L5'] = team_games['Win'].rolling(window=5, min_periods=1).mean().shift(1)
        
        # Additional rolling features
        team_games['PPG_L3'] = team_games['TeamScore'].rolling(window=3, min_periods=1).mean().shift(1)
        team_games['PAPG_L3'] = team_games['OppScore'].rolling(window=3, min_periods=1).mean().shift(1)
        team_games['WinRate_L3'] = team_games['Win'].rolling(window=3, min_periods=1).mean().shift(1)
        
        # Fill NaNs with reasonable defaults (for first few games of season)
        team_games[['PPG_L5', 'PAPG_L5', 'WinRate_L5', 'PPG_L3', 'PAPG_L3', 'WinRate_L3']] = \
            team_games[['PPG_L5', 'PAPG_L5', 'WinRate_L5', 'PPG_L3', 'PAPG_L3', 'WinRate_L3']].fillna(0)
        
        team_features.append(team_games)
    
    if not team_features:
        print("No team features created!")
        return pd.DataFrame()
    
    return pd.concat(team_features, ignore_index=True)

def merge_features(game_data, team_features):
    """Merge game data with team features."""
    if team_features.empty:
        print("No team features to merge!")
        return game_data
    
    print("Merging features...")
    
    # Merge home team features
    final_df = game_data.merge(
        team_features.add_prefix('Home_'),
        left_on=['Season', 'WeekNum', 'HomeTeam'],
        right_on=['Home_Season', 'Home_WeekNum', 'Home_Team'],
        how='left'
    )
    
    # Merge away team features
    final_df = final_df.merge(
        team_features.add_prefix('Away_'),
        left_on=['Season', 'WeekNum', 'AwayTeam'],
        right_on=['Away_Season', 'Away_WeekNum', 'Away_Team'],
        how='left'
    )
    
    # Drop duplicate columns
    duplicate_cols = [col for col in final_df.columns 
                     if col.startswith(('Home_Season', 'Home_WeekNum', 'Home_Date',
                                       'Away_Season', 'Away_WeekNum', 'Away_Date',
                                       'Home_Team', 'Away_Team'))]
    final_df = final_df.drop(columns=duplicate_cols)
    
    # Fill any remaining NaNs with 0
    final_df = final_df.fillna(0)
    
    print(f"Final features: {len(final_df)} rows, {len(final_df.columns)} columns")
    return final_df

def main():
    # Define paths
    data_dir = '/Users/aaron_green/Desktop/gameDay_Guru/app/data'
    raw_data_path = os.path.join(data_dir, '2017-2025_scores.csv')
    output_path = os.path.join(data_dir, 'final_features.csv')
    
    # Load and clean data
    df = load_data(raw_data_path)
    
    # Create team features
    team_features = create_team_features(df)
    
    # Merge features
    final_features = merge_features(df, team_features)
    
    # Save to CSV
    final_features.to_csv(output_path, index=False)
    print(f"\nFeatures saved to: {output_path}")
    print(f"Total features created: {len(final_features.columns)}")
    print(f"Sample columns: {final_features.columns[:10].tolist()}")

if __name__ == "__main__":
    main()