# 🏈 GameDay Guru - NFL Game Predictor

An advanced NFL game prediction system that uses machine learning to predict game outcomes, point spreads, and over/under totals based on historical data and team performance metrics.

## 📊 Overview

GameDay Guru analyzes NFL game data from 2017-2025 to build predictive models that can forecast:
- **Game Winners**: Home team vs Away team predictions
- **Point Spreads**: Expected margin of victory
- **Total Points**: Over/Under predictions
- **Game Statistics**: Team performance insights

## 🚀 Features

- **Data Processing**: Automated cleaning and feature engineering from raw NFL scores
- **Team Analytics**: Rolling statistics (PPG, PAPG, Win Rate) over last 5 games
- **Machine Learning**: Multiple ML models (Random Forest, Gradient Boosting, Logistic Regression)
- **Performance Tracking**: Season-long and historical team performance metrics
- **Web Interface**: User-friendly prediction dashboard (coming soon)

## 📁 Project Structure

```
gameDay_Guru/
├── app/
│   ├── main.py                 # Main application entry point
│   ├── data/
│   │   ├── 2017-2025_scores.csv    # Raw NFL game data
│   │   ├── cleaned_nfl_data.csv    # Processed game data
│   │   └── final_features.csv      # ML-ready feature dataset
│   ├── models/                 # Trained ML models
│   ├── services/
│   │   ├── elo.py             # ELO rating system
│   │   ├── features.py        # Feature engineering utilities
│   │   └── predict.py         # Prediction engine
│   └── web/
│       └── templates/         # HTML templates
├── scripts/
│   ├── build_features.py      # Data cleaning & feature engineering
│   └── train_model.py         # ML model training pipeline
├── tests/                     # Unit tests
├── requirements.txt           # Python dependencies
└── README.md                  # This file
```

## 🛠️ Installation

1. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd gameDay_Guru
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Build features and train models:**
   ```bash
   python scripts/build_features.py
   python scripts/train_model.py
   ```

## 📈 Data Features

### Game-Level Features
- Total Points, Point Differential
- Home/Away performance
- Day of week (Prime time games)
- Season, Week, Playoff indicators

### Team Performance Metrics
- **Rolling Averages** (Last 5 games):
  - Points Per Game (PPG)
  - Points Allowed Per Game (PAPG)
  - Win Rate
- **Season Statistics**:
  - Season PPG, PAPG
  - Win Percentage
  - Home/Away splits

## 🤖 Machine Learning Models

- **Random Forest**: Ensemble method for robust predictions
- **Gradient Boosting**: Advanced boosting for complex patterns
- **Logistic Regression**: Linear baseline model
- **Cross-Validation**: 5-fold CV for model evaluation
- **Hyperparameter Tuning**: Grid search optimization

## 📊 Model Performance

*Model performance metrics will be updated after training completion*

## 🎯 Usage

### Data Processing
```bash
# Clean raw data and create features
python scripts/build_features.py
```

### Model Training
```bash
# Train and evaluate ML models
python scripts/train_model.py
```

### Making Predictions
```python
# Example prediction code (coming soon)
from app.services.predict import GamePredictor

predictor = GamePredictor()
result = predictor.predict_game("Chiefs", "Bills", week=10, season=2025)
print(f"Predicted winner: {result['winner']}")
print(f"Confidence: {result['confidence']:.2%}")
```

## 📋 Data Source

- **Dataset**: NFL game scores from 2017-2025
- **Coverage**: Regular season, playoffs, postseason
- **Teams**: All 32 NFL teams with historical name changes
- **Features**: Scores, records, game metadata

## 🔮 Future Enhancements

- [ ] Web dashboard for real-time predictions
- [ ] Player injury data integration
- [ ] Weather conditions analysis
- [ ] Vegas betting line comparisons
- [ ] API for external integrations
- [ ] Advanced ELO rating system
- [ ] Real-time game updates

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/new-feature`)
3. Commit changes (`git commit -am 'Add new feature'`)
4. Push to branch (`git push origin feature/new-feature`)
5. Create a Pull Request
---

**Disclaimer**: This project is for educational and entertainment purposes. Please gamble responsibly and within your means.