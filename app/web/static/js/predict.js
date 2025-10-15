// Prediction page JavaScript

document.addEventListener('DOMContentLoaded', function() {
    const predictBtn = document.getElementById('predict-btn');
    const homeTeamSelect = document.getElementById('home-team');
    const awayTeamSelect = document.getElementById('away-team');
    const weekInput = document.getElementById('week');
    const seasonInput = document.getElementById('season');
    const loadingDiv = document.getElementById('loading');
    const resultsDiv = document.getElementById('results');
    const errorDiv = document.getElementById('error-message');

    // Prevent selecting the same team for both home and away
    homeTeamSelect.addEventListener('change', function() {
        updateAwayTeamOptions();
    });

    awayTeamSelect.addEventListener('change', function() {
        updateHomeTeamOptions();
    });

    function updateAwayTeamOptions() {
        const selectedHome = homeTeamSelect.value;
        const awayOptions = awayTeamSelect.querySelectorAll('option');
        
        awayOptions.forEach(option => {
            if (option.value === selectedHome && option.value !== '') {
                option.disabled = true;
                option.style.color = '#666';
            } else {
                option.disabled = false;
                option.style.color = '';
            }
        });
    }

    function updateHomeTeamOptions() {
        const selectedAway = awayTeamSelect.value;
        const homeOptions = homeTeamSelect.querySelectorAll('option');
        
        homeOptions.forEach(option => {
            if (option.value === selectedAway && option.value !== '') {
                option.disabled = true;
                option.style.color = '#666';
            } else {
                option.disabled = false;
                option.style.color = '';
            }
        });
    }

    // Handle prediction button click
    predictBtn.addEventListener('click', async function() {
        const homeTeam = homeTeamSelect.value;
        const awayTeam = awayTeamSelect.value;

        // Validation
        if (!homeTeam || !awayTeam) {
            showError('Please select both home and away teams');
            return;
        }

        if (homeTeam === awayTeam) {
            showError('Please select different teams');
            return;
        }

        // Get optional parameters
        const week = weekInput.value ? parseInt(weekInput.value) : null;
        const season = seasonInput.value ? parseInt(seasonInput.value) : null;

        // Show loading, hide results and errors
        loadingDiv.classList.add('show');
        resultsDiv.classList.remove('show');
        errorDiv.classList.remove('show');
        predictBtn.disabled = true;

        try {
            // Make API request
            const response = await fetch('/api/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({
                    home_team: homeTeam,
                    away_team: awayTeam,
                    week: week,
                    season: season
                })
            });

            const data = await response.json();

            if (!response.ok) {
                throw new Error(data.error || 'Prediction failed');
            }

            // Display results
            displayResults(data);

        } catch (error) {
            showError(error.message || 'An error occurred while making the prediction');
            console.error('Prediction error:', error);
        } finally {
            loadingDiv.classList.remove('show');
            predictBtn.disabled = false;
        }
    });

    function displayResults(data) {
        // Update matchup
        document.getElementById('result-home-team').textContent = data.home_team;
        document.getElementById('result-away-team').textContent = data.away_team;

        // Update winner
        document.getElementById('predicted-winner').textContent = data.predicted_winner;
        document.getElementById('confidence').textContent = formatPercentage(data.confidence);

        // Update probability labels
        document.getElementById('home-team-label').textContent = data.home_team;
        document.getElementById('away-team-label').textContent = data.away_team;

        // Update home team probability
        const homeProb = data.home_win_probability;
        document.getElementById('home-probability-text').textContent = formatPercentage(homeProb);
        document.getElementById('home-probability-bar').style.width = formatPercentage(homeProb);

        // Update away team probability
        const awayProb = data.away_win_probability;
        document.getElementById('away-probability-text').textContent = formatPercentage(awayProb);
        document.getElementById('away-probability-bar').style.width = formatPercentage(awayProb);

        // Show results with animation
        setTimeout(() => {
            resultsDiv.classList.add('show');
            resultsDiv.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
        }, 100);
    }

    function showError(message) {
        errorDiv.textContent = '! ' + message;
        errorDiv.classList.add('show');
        setTimeout(() => {
            errorDiv.classList.remove('show');
        }, 5000);
    }

    function formatPercentage(value) {
        return (value * 100).toFixed(1) + '%';
    }
});
