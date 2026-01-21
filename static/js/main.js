// Main JavaScript for Telecom Churn Predictor

let predictionChart = null;
const API_BASE_URL = ''; // Empty string for same origin

document.addEventListener('DOMContentLoaded', function() {
    console.log('Telecom Churn Predictor initialized');
    
    // Initialize components
    initSliders();
    initCharts();
    initEventListeners();
    
    // Check API status on load
    checkAPIStatus();
    
    // Load initial stats
    loadStats();
});

function initSliders() {
    const sliders = document.querySelectorAll('.slider');
    sliders.forEach(slider => {
        const valueId = slider.id + 'Value';
        const valueElement = document.getElementById(valueId);
        
        if (valueElement) {
            updateSliderValue(slider, valueElement);
            
            slider.addEventListener('input', () => {
                updateSliderValue(slider, valueElement);
            });
        }
    });
}

function updateSliderValue(slider, valueElement) {
    let value = slider.value;
    let formattedValue = value;
    
    if (slider.id === 'tenure') {
        formattedValue = value + ' months';
    } else if (slider.id === 'monthlyCharge') {
        formattedValue = '$' + value;
    }
    
    valueElement.textContent = formattedValue;
}

function initCharts() {
    const ctx = document.getElementById('predictionChart');
    if (!ctx) return;
    
    predictionChart = new Chart(ctx.getContext('2d'), {
        type: 'doughnut',
        data: {
            labels: ['Will Stay', 'Will Churn'],
            datasets: [{
                data: [77, 23],
                backgroundColor: ['#10b981', '#ef4444'],
                borderWidth: 2,
                borderColor: '#1f2937'
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    position: 'bottom',
                    labels: {
                        color: '#d1d5db',
                        font: { size: 14 }
                    }
                }
            }
        }
    });
}

function initEventListeners() {
    // Predict button
    const predictBtn = document.getElementById('predictBtn');
    if (predictBtn) {
        predictBtn.addEventListener('click', makePrediction);
    }
    
    // Navigation
    const navLinks = document.querySelectorAll('.nav-link');
    navLinks.forEach(link => {
        link.addEventListener('click', function() {
            navLinks.forEach(l => l.classList.remove('active'));
            this.classList.add('active');
        });
    });
    
    // Mobile menu
    const mobileMenuBtn = document.querySelector('.mobile-menu-btn');
    if (mobileMenuBtn) {
        mobileMenuBtn.addEventListener('click', toggleMobileMenu);
    }
}

async function makePrediction() {
    const predictBtn = document.getElementById('predictBtn');
    const originalText = predictBtn.innerHTML;
    
    try {
        predictBtn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Predicting...';
        predictBtn.disabled = true;
        
        // Get input values
        const inputs = {
            tenure: parseInt(document.getElementById('tenure').value),
            monthly_charge: parseInt(document.getElementById('monthlyCharge').value),
            contract: document.getElementById('contract').value,
            internet_type: document.getElementById('internetType').value,
            online_security: document.getElementById('onlineSecurity').value
        };
        
        // Make API call
        const response = await fetch('/api/predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify(inputs)
        });
        
        const result = await response.json();
        
        if (result.success) {
            updatePredictionUI(result);
            updateResultTimestamp();
        } else {
            showError(result.error || 'Prediction failed');
        }
    } catch (error) {
        console.error('Prediction error:', error);
        showError('Failed to make prediction. Please try again.');
        
        // Demo fallback
        const demoResult = {
            probability: Math.random() * 100,
            risk_level: Math.random() > 0.7 ? 'High' : Math.random() > 0.4 ? 'Medium' : 'Low',
            recommendation: 'Sample recommendation'
        };
        updatePredictionUI(demoResult);
    } finally {
        predictBtn.innerHTML = originalText;
        predictBtn.disabled = false;
    }
}

function updatePredictionUI(result) {
    const riskMeter = document.getElementById('riskMeter');
    const riskLabel = document.getElementById('riskLabel');
    const probability = document.getElementById('probability');
    const resultMessage = document.getElementById('resultMessage');
    const confidenceValue = document.getElementById('confidenceValue');
    
    const riskPercentage = result.probability * 100;
    
    // Update meter
    riskMeter.style.width = riskPercentage + '%';
    
    // Update colors and messages
    let color, message, confidence;
    if (result.risk_level === 'High') {
        color = '#ef4444';
        message = '⚠️ High risk of churn. Immediate action recommended.';
        confidence = 'High';
    } else if (result.risk_level === 'Medium') {
        color = '#f59e0b';
        message = '⚠️ Medium risk. Consider retention strategies.';
        confidence = 'Medium';
    } else {
        color = '#10b981';
        message = '✅ Low risk of churn. Customer likely to stay.';
        confidence = 'High';
    }
    
    riskMeter.style.background = color;
    riskLabel.textContent = result.risk_level + ' Risk';
    riskLabel.style.color = color;
    probability.textContent = `Probability: ${riskPercentage.toFixed(1)}%`;
    resultMessage.innerHTML = `<i class="fas fa-${result.risk_level === 'Low' ? 'check' : 'exclamation'}-circle"></i><span>${message}</span>`;
    confidenceValue.textContent = confidence;
    
    // Update chart
    if (predictionChart) {
        predictionChart.data.datasets[0].data = [100 - riskPercentage, riskPercentage];
        predictionChart.data.datasets[0].backgroundColor[1] = color;
        predictionChart.update();
    }
}

function updateResultTimestamp() {
    const timestampElement = document.getElementById('resultTimestamp');
    if (timestampElement) {
        const now = new Date();
        timestampElement.textContent = now.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
    }
}

async function checkAPIStatus() {
    try {
        const response = await fetch('/api/health');
        const data = await response.json();
        
        const indicator = document.getElementById('apiStatusIndicator');
        const statusText = document.getElementById('apiStatusText');
        
        if (indicator && statusText) {
            if (data.status === 'healthy') {
                indicator.className = 'status-indicator online';
                statusText.textContent = 'API Status: Online';
            } else {
                indicator.className = 'status-indicator offline';
                statusText.textContent = 'API Status: Offline';
            }
        }
    } catch (error) {
        console.error('API status check failed:', error);
        const indicator = document.getElementById('apiStatusIndicator');
        const statusText = document.getElementById('apiStatusText');
        if (indicator && statusText) {
            indicator.className = 'status-indicator offline';
            statusText.textContent = 'API Status: Offline';
        }
    }
}

async function loadStats() {
    try {
        const response = await fetch('/api/stats');
        const stats = await response.json();
        
        // Update UI elements if they exist
        const elements = {
            'totalCustomers': document.getElementById('totalCustomers'),
            'churnRate': document.getElementById('churnRate'),
            'modelAccuracy': document.getElementById('modelAccuracy'),
            'featuresUsed': document.getElementById('featuresUsed')
        };
        
        for (const [id, element] of Object.entries(elements)) {
            if (element) {
                if (id === 'modelAccuracy' && stats.accuracy) {
                    element.textContent = (stats.accuracy * 100).toFixed(0) + '%';
                } else if (stats[id]) {
                    element.textContent = stats[id];
                }
            }
        }
    } catch (error) {
        console.error('Failed to load stats:', error);
    }
}

function showNotification(message, type = 'info') {
    // Remove existing notifications
    const existing = document.querySelector('.notification');
    if (existing) existing.remove();
    
    // Create notification
    const notification = document.createElement('div');
    notification.className = `notification ${type}`;
    notification.innerHTML = `
        <div class="notification-content">
            <i class="fas fa-${type === 'success' ? 'check' : type === 'error' ? 'exclamation' : 'info'}-circle"></i>
            <span>${message}</span>
        </div>
        <button class="notification-close">
            <i class="fas fa-times"></i>
        </button>
    `;
    
    document.body.appendChild(notification);
    
    // Add styles if not present
    if (!document.querySelector('#notification-styles')) {
        const styles = document.createElement('style');
        styles.id = 'notification-styles';
        styles.textContent = `
            .notification {
                position: fixed;
                top: 20px;
                right: 20px;
                background: rgba(31, 41, 55, 0.95);
                border-radius: 10px;
                padding: 1rem 1.5rem;
                display: flex;
                align-items: center;
                gap: 1rem;
                z-index: 9999;
                border-left: 4px solid #6366f1;
                animation: slideLeft 0.3s ease-out;
                max-width: 400px;
                backdrop-filter: blur(10px);
            }
            .notification.success { border-left-color: #10b981; }
            .notification.error { border-left-color: #ef4444; }
            .notification-content { display: flex; align-items: center; gap: 0.75rem; color: white; }
            .notification-close { background: none; border: none; color: #9ca3af; cursor: pointer; }
        `;
        document.head.appendChild(styles);
    }
    
    // Auto remove
    setTimeout(() => {
        notification.style.animation = 'slideRight 0.3s ease-out forwards';
        setTimeout(() => notification.remove(), 300);
    }, 5000);
    
    // Close button
    notification.querySelector('.notification-close').addEventListener('click', () => {
        notification.style.animation = 'slideRight 0.3s ease-out forwards';
        setTimeout(() => notification.remove(), 300);
    });
}

function showError(message) {
    showNotification(message, 'error');
}

function toggleMobileMenu() {
    const navLinks = document.querySelector('.nav-links');
    if (navLinks) {
        navLinks.classList.toggle('active');
    }
}

// Export functions for use in other scripts
window.telecomChurn = {
    makePrediction,
    checkAPIStatus,
    showNotification,
    showError
};