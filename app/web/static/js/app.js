// Main JavaScript for GameDay Guru

// Smooth scroll for navigation links
document.querySelectorAll('a[href^="#"]').forEach(anchor => {
    anchor.addEventListener('click', function (e) {
        e.preventDefault();
        const target = document.querySelector(this.getAttribute('href'));
        if (target) {
            target.scrollIntoView({
                behavior: 'smooth'
            });
        }
    });
});

// Add active class to current nav link
const currentLocation = window.location.pathname;
const navLinks = document.querySelectorAll('.nav-links a');
navLinks.forEach(link => {
    if (link.getAttribute('href') === currentLocation) {
        link.style.color = '#ff6b35';
    }
});

// Utility function to format percentage
function formatPercentage(value) {
    return (value * 100).toFixed(1) + '%';
}

// Utility function to show error message
function showError(message) {
    const errorDiv = document.getElementById('error-message');
    if (errorDiv) {
        errorDiv.textContent = message;
        errorDiv.classList.add('show');
        setTimeout(() => {
            errorDiv.classList.remove('show');
        }, 5000);
    }
}

// Initialize tooltips or other interactive elements
document.addEventListener('DOMContentLoaded', function() {
    console.log('GameDay Guru loaded successfully');
});
