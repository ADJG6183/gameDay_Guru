# Running the GameDay Guru Web Application

## Quick Start

1. **Install Dependencies:**
```bash
pip install -r requirements.txt
```

2. **Run the Flask Application:**
```bash
cd /Users/aaron_green/Desktop/gameDay_Guru
python app/main.py
```

3. **Open in Browser:**
Navigate to: `http://localhost:5000`

## Application Routes

- **Home:** `http://localhost:5000/` - Landing page with features
- **Predict:** `http://localhost:5000/predict` - Interactive prediction interface
- **About:** `http://localhost:5000/about` - Information about the model

## API Endpoint

### POST `/api/predict`

Request body:
```json
{
  "home_team": "Chiefs",
  "away_team": "Bills",
  "week": 10,
  "season": 2025
}
```

Response:
```json
{
  "home_team": "Chiefs",
  "away_team": "Bills",
  "home_win_probability": 0.654,
  "away_win_probability": 0.346,
  "predicted_winner": "Chiefs",
  "confidence": 0.654
}
```

## Project Structure

```
app/
├── main.py                    # Flask application
├── services/
│   └── predict.py            # Prediction service
├── web/
│   ├── static/
│   │   ├── css/
│   │   │   └── style.css    # Modern, responsive styles
│   │   └── js/
│   │       ├── app.js       # General utilities
│   │       └── predict.js   # Prediction page logic
│   └── templates/
│       ├── base.html        # Base template
│       ├── index.html       # Home page
│       ├── predict.html     # Prediction interface
│       └── about.html       # About page
└── models/
    └── nfl_predictor.pkl    # Trained model
```

## Features

- **Modern UI:** Rounded cards, smooth animations, gradient backgrounds
- **Interactive Team Selection:** Prevents selecting the same team twice
- **Real-time Predictions:** Instant results with probability breakdowns
- **Responsive Design:** Works on desktop, tablet, and mobile
- **ESPN-style Interface:** Professional sports prediction layout

## Troubleshooting

If you encounter import errors, ensure you're running from the project root:
```bash
cd /Users/aaron_green/Desktop/gameDay_Guru
python app/main.py
```

If the model file is not found, ensure `app/models/nfl_predictor.pkl` exists by running:
```bash
python scripts/train_model.py
```
