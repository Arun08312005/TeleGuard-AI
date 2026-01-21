// Dashboard JavaScript

let performanceChart = null;
let distributionChart = null;
const API_BASE_URL = '';

// Dashboard state
const dashboardState = {
    isLoading: false,
    lastUpdate: null,
    predictions: [],
    stats: {}
};

document.addEventListener('DOMContentLoaded', function() {
    console.log('Dashboard initialized');
    
    // Initialize dashboard
    initDashboardCharts();
    initDashboardListeners();
    loadDashboardData();
    
    // Start periodic updates
    startLiveUpdates();
});

function initDashboardCharts() {
    // Performance Chart
    const perfCtx = document.getElementById('performanceChart');
    if (perfCtx) {
        performanceChart = new Chart(perfCtx.getContext('2d'), {
            type: 'line',
            data: {
                labels: ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul'],
                datasets: [{
                    label: 'Accuracy',
                    data: [82, 84, 83, 85, 86, 87, 88],
                    borderColor: '#6366f1',
                    backgroundColor: 'rgba(99, 102, 241, 0.1)',
                    borderWidth: 3,
                    tension: 0.4,
                    fill: true
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { labels: { color: '#d1d5db' } }
                },
                scales: {
                    x: { grid: { color: 'rgba(255, 255, 255, 0.1)' }, ticks: { color: '#d1d5db' } },
                    y: { 
                        beginAtZero: false, min: 80, max: 100,
                        grid: { color: 'rgba(255, 255, 255, 0.1)' },
                        ticks: { 
                            color: '#d1d5db',
                            callback: function(value) { return value + '%'; }
                        }
                    }
                }
            }
        });
    }
    
    // Distribution Chart
    const distCtx = document.getElementById('distributionChart');
    if (distCtx) {
        distributionChart = new Chart(distCtx.getContext('2d'), {
            type: 'doughnut',
            data: {
                labels: ['Stayed', 'Churned', 'At Risk'],
                datasets: [{
                    data: [65, 20, 15],
                    backgroundColor: ['#10b981', '#ef4444', '#f59e0b'],
                    borderWidth: 2,
                    borderColor: '#1f2937'
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { position: 'bottom', labels: { color: '#d1d5db' } }
                }
            }
        });
    }
}

function initDashboardListeners() {
    // Refresh dashboard
    const refreshBtn = document.getElementById('refreshDashboard');
    if (refreshBtn) {
        refreshBtn.addEventListener('click', loadDashboardData);
    }
    
    // Load predictions
    const loadPredBtn = document.getElementById('loadPredictions');
    if (loadPredBtn) {
        loadPredBtn.addEventListener('click', loadPredictions);
    }
    
    // Train model
    const trainBtn = document.getElementById('trainModelBtn');
    if (trainBtn) {
        trainBtn.addEventListener('click', trainModelFromDashboard);
    }
    
    // Export dashboard
    const exportBtn = document.getElementById('exportDashboard');
    if (exportBtn) {
        exportBtn.addEventListener('click', exportDashboardData);
    }
    
    // Test size slider
    const testSizeSlider = document.getElementById('testSize');
    const testSizeValue = document.getElementById('testSizeValue');
    if (testSizeSlider && testSizeValue) {
        testSizeSlider.addEventListener('input', function() {
            testSizeValue.textContent = this.value + '%';
        });
    }
}

async function loadDashboardData() {
    if (dashboardState.isLoading) return;
    
    try {
        dashboardState.isLoading = true;
        showLoading('Loading dashboard data...');
        
        // Load stats
        await loadStats();
        
        // Load predictions
        await loadPredictions();
        
        // Load visualizations
        await loadVisualizations();
        
        // Load features
        await loadFeatures();
        
        dashboardState.lastUpdate = new Date();
        updateLastUpdated();
        
        showNotification('Dashboard refreshed successfully!', 'success');
    } catch (error) {
        console.error('Failed to load dashboard data:', error);
        showError('Failed to refresh dashboard data');
    } finally {
        dashboardState.isLoading = false;
        hideLoading();
    }
}

async function loadStats() {
    try {
        const response = await fetch('/api/stats');
        const stats = await response.json();
        
        dashboardState.stats = stats;
        
        // Update UI
        const elements = {
            'totalCustomers': document.getElementById('totalCustomers'),
            'churnRate': document.getElementById('churnRate'),
            'modelAccuracy': document.getElementById('modelAccuracy'),
            'featuresUsed': document.getElementById('featuresUsed'),
            'apiStatus': document.getElementById('apiStatus')
        };
        
        for (const [id, element] of Object.entries(elements)) {
            if (element) {
                if (id === 'modelAccuracy' && stats.accuracy) {
                    element.textContent = (stats.accuracy * 100).toFixed(0) + '%';
                } else if (id === 'apiStatus') {
                    element.textContent = stats.api_status || 'Online';
                    element.className = `status ${stats.api_status === 'operational' ? 'online' : 'offline'}`;
                } else if (stats[id]) {
                    element.textContent = stats[id];
                }
            }
        }
        
        return stats;
    } catch (error) {
        console.error('Failed to load stats:', error);
        throw error;
    }
}

async function loadPredictions() {
    try {
        const response = await fetch('/api/sample_data');
        const data = await response.json();
        
        if (data.success && data.customers) {
            dashboardState.predictions = data.customers;
            updatePredictionsTable(data.customers);
        }
        
        return data.customers || [];
    } catch (error) {
        console.error('Failed to load predictions:', error);
        return [];
    }
}

function updatePredictionsTable(predictions) {
    const tableBody = document.getElementById('predictionsTable');
    if (!tableBody) return;
    
    tableBody.innerHTML = predictions.map(pred => `
        <tr>
            <td>${pred.id}</td>
            <td>
                <span class="risk-badge risk-${pred.risk.toLowerCase()}">
                    ${pred.risk}
                </span>
            </td>
            <td>${(pred.probability * 100).toFixed(1)}%</td>
            <td>${pred.prediction === 1 ? 'At Risk' : 'Staying'}</td>
            <td>${new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}</td>
            <td>
                <button class="action-btn" onclick="viewCustomer('${pred.id}')">
                    <i class="fas fa-eye"></i>
                </button>
            </td>
        </tr>
    `).join('');
}

async function loadVisualizations() {
    try {
        const response = await fetch('/api/stats');
        const stats = await response.json();
        
        const vizGallery = document.getElementById('vizGallery');
        if (!vizGallery) return;
        
        let html = '';
        
        if (stats.visualizations) {
            const viz = stats.visualizations;
            
            if (viz.confusion_matrix) {
                html += `
                    <div class="viz-item">
                        <img src="${viz.confusion_matrix}" alt="Confusion Matrix" 
                             onerror="this.src='https://via.placeholder.com/300x200?text=Confusion+Matrix'">
                        <div class="viz-caption">Confusion Matrix</div>
                    </div>
                `;
            }
            
            if (viz.class_distribution) {
                html += `
                    <div class="viz-item">
                        <img src="${viz.class_distribution}" alt="Class Distribution"
                             onerror="this.src='https://via.placeholder.com/300x200?text=Class+Distribution'">
                        <div class="viz-caption">Class Distribution</div>
                    </div>
                `;
            }
            
            if (viz.probability_distribution) {
                html += `
                    <div class="viz-item">
                        <img src="${viz.probability_distribution}" alt="Probability Distribution"
                             onerror="this.src='https://via.placeholder.com/300x200?text=Probability+Distribution'">
                        <div class="viz-caption">Probability Distribution</div>
                    </div>
                `;
            }
        }
        
        if (!html) {
            html = '<p class="no-viz">No visualizations available. Train the model first.</p>';
        }
        
        vizGallery.innerHTML = html;
    } catch (error) {
        console.error('Failed to load visualizations:', error);
    }
}

async function loadFeatures() {
    try {
        // This would normally come from an API endpoint
        const features = [
            { name: 'Tenure', importance: 95 },
            { name: 'Contract Type', importance: 88 },
            { name: 'Monthly Charges', importance: 82 },
            { name: 'Internet Service', importance: 76 },
            { name: 'Payment Method', importance: 71 }
        ];
        
        const featureList = document.getElementById('featureList');
        if (featureList) {
            featureList.innerHTML = features.map(feat => `
                <div class="feature-item">
                    <span class="feature-name">${feat.name}</span>
                    <div class="feature-bar">
                        <div class="bar-fill" style="width: ${feat.importance}%"></div>
                    </div>
                    <span class="feature-value">${feat.importance}%</span>
                </div>
            `).join('');
        }
    } catch (error) {
        console.error('Failed to load features:', error);
    }
}

async function trainModelFromDashboard() {
    const trainBtn = document.getElementById('trainModelBtn');
    const statusIndicator = document.querySelector('.status-indicator');
    const statusText = document.querySelector('.training-status span');
    const progressBar = document.querySelector('.progress-fill');
    
    try {
        // Update UI
        trainBtn.disabled = true;
        trainBtn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Training...';
        statusIndicator.className = 'status-indicator training';
        statusText.textContent = 'Training in progress...';
        
        if (progressBar) {
            progressBar.style.width = '0%';
            progressBar.style.transition = 'width 0.3s ease';
        }
        
        // Simulate progress
        let progress = 0;
        const progressInterval = setInterval(() => {
            progress += 10;
            if (progressBar) {
                progressBar.style.width = progress + '%';
            }
            if (progress >= 90) {
                clearInterval(progressInterval);
            }
        }, 500);
        
        // Make API call
        const response = await fetch('/api/train', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            }
        });
        
        const result = await response.json();
        
        clearInterval(progressInterval);
        
        if (result.success) {
            if (progressBar) {
                progressBar.style.width = '100%';
            }
            
            // Update UI
            statusIndicator.className = 'status-indicator idle';
            statusText.textContent = 'Model Ready';
            
            // Show success message
            showNotification(
                `Model trained successfully! Accuracy: ${(result.accuracy * 100).toFixed(2)}%`,
                'success'
            );
            
            // Reload data
            setTimeout(() => {
                loadDashboardData();
            }, 1000);
            
        } else {
            throw new Error(result.error || 'Training failed');
        }
    } catch (error) {
        console.error('Training error:', error);
        
        // Update UI for error
        statusIndicator.className = 'status-indicator error';
        statusText.textContent = 'Training Failed';
        
        showError(error.message || 'Failed to train model');
    } finally {
        // Reset button
        trainBtn.disabled = false;
        trainBtn.innerHTML = '<i class="fas fa-play"></i> Train Model';
        
        // Reset progress bar
        setTimeout(() => {
            if (progressBar) {
                progressBar.style.width = '0%';
            }
        }, 2000);
    }
}

function exportDashboardData() {
    const data = {
        timestamp: new Date().toISOString(),
        dashboardState: dashboardState,
        stats: dashboardState.stats,
        predictions: dashboardState.predictions
    };
    
    const dataStr = JSON.stringify(data, null, 2);
    const dataBlob = new Blob([dataStr], { type: 'application/json' });
    const url = URL.createObjectURL(dataBlob);
    
    const link = document.createElement('a');
    link.href = url;
    link.download = `telecom-dashboard-${new Date().getTime()}.json`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    
    showNotification('Dashboard data exported successfully!', 'success');
}

function updateLastUpdated() {
    const element = document.getElementById('lastUpdated');
    if (element && dashboardState.lastUpdate) {
        element.textContent = dashboardState.lastUpdate.toLocaleTimeString();
    }
}

function startLiveUpdates() {
    // Update predictions every 30 seconds
    setInterval(() => {
        if (document.visibilityState === 'visible') {
            loadPredictions();
            updateLastUpdated();
        }
    }, 30000);
    
    // Update stats every minute
    setInterval(() => {
        if (document.visibilityState === 'visible') {
            loadStats();
        }
    }, 60000);
}

function showLoading(message = 'Loading...') {
    const overlay = document.getElementById('loadingOverlay');
    const messageElement = document.getElementById('loadingMessage');
    
    if (overlay) {
        overlay.style.display = 'flex';
    }
    
    if (messageElement && message) {
        messageElement.textContent = message;
    }
}

function hideLoading() {
    const overlay = document.getElementById('loadingOverlay');
    if (overlay) {
        overlay.style.display = 'none';
    }
}

function showNotification(message, type = 'info') {
    // Use the function from main.js if available
    if (window.telecomChurn && window.telecomChurn.showNotification) {
        window.telecomChurn.showNotification(message, type);
    } else {
        // Fallback implementation
        alert(`${type.toUpperCase()}: ${message}`);
    }
}

function showError(message) {
    showNotification(message, 'error');
}

// Global functions for use in HTML onclick handlers
window.viewCustomer = function(customerId) {
    showNotification(`Viewing customer ${customerId}`, 'info');
};

window.exportDashboardData = exportDashboardData;
window.trainModelFromDashboard = trainModelFromDashboard;