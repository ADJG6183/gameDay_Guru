import argparse
import sys
sys.path.append('/Users/aaron_green/Desktop/gameDay_Guru')
from app.services.predict import predict_game

def main():
	parser = argparse.ArgumentParser(description="NFL GameDay Guru CLI - Predict NFL game outcomes")
	parser.add_argument('--home', required=True, help='Home team name (e.g. Chiefs)')
	parser.add_argument('--away', required=True, help='Away team name (e.g. Bills)')
	parser.add_argument('--week', type=int, default=None, help='Week number (optional)')
	parser.add_argument('--season', type=int, default=None, help='Season year (optional)')
	args = parser.parse_args()

	result = predict_game(args.home, args.away, week=args.week, season=args.season)

	print(f"\nPrediction for {args.home} (Home) vs {args.away} (Away):")
	print(f"Predicted Winner: {result['predicted_winner']}")
	print(f"Home Win Probability: {result['home_win_probability']:.1%}")
	print(f"Away Win Probability: {result['away_win_probability']:.1%}")
	print(f"Confidence: {result['confidence']:.1%}")

if __name__ == "__main__":
	main()
