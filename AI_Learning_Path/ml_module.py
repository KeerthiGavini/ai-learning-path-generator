"""
Simple ML Module for Learning Path
All ML code in one file
"""
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import io
import base64

class SimpleML:
    """Simple ML implementation"""
    
    def __init__(self):
        self.model = RandomForestRegressor(n_estimators=50, random_state=42)
        self.scaler = StandardScaler()
        self.is_trained = False
        self.feature_names = ['Education', 'Style', 'Study Hours', 'Completed', 
                             'Confidence', 'Score', 'Total Hours', 'Streak', 'Target']
    
    def train(self):
        """Train on synthetic data"""
        print("🤖 Training ML model...")
        
        # Create synthetic data
        np.random.seed(42)
        n = 100
        
        X = np.zeros((n, 9))
        X[:, 0] = np.random.randint(0, 4, n)  # Education
        X[:, 1] = np.random.randint(0, 4, n)  # Style
        X[:, 2] = np.random.uniform(0.5, 4, n)  # Hours
        X[:, 3] = np.random.randint(0, 20, n)  # Completed
        X[:, 4] = np.random.uniform(30, 95, n)  # Confidence
        X[:, 5] = np.random.uniform(40, 95, n)  # Score
        X[:, 6] = np.random.uniform(5, 50, n)  # Total hours
        X[:, 7] = np.random.randint(0, 30, n)  # Streak
        X[:, 8] = np.random.randint(0, 4, n)   # Target
        
        # Target: learning potential
        y = 0.3 + 0.6 * (
            0.2 * (X[:, 0] / 3) +
            0.25 * (X[:, 5] / 95) +
            0.15 * (X[:, 3] / 19) +
            0.15 * (X[:, 4] / 95) +
            0.25 * np.random.randn(n)
        )
        y = np.clip(y, 0.2, 0.9)
        
        # Split
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Scale
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train
        self.model.fit(X_train_scaled, y_train)
        self.is_trained = True
        
        # Predict
        y_pred = self.model.predict(X_test_scaled)
        
        # Metrics
        metrics = {
            'mse': float(mean_squared_error(y_test, y_pred)),
            'rmse': float(np.sqrt(mean_squared_error(y_test, y_pred))),
            'mae': float(mean_absolute_error(y_test, y_pred)),
            'r2': float(r2_score(y_test, y_pred)),
            'samples': len(y_test)
        }
        
        return metrics, y_test, y_pred, self.model.feature_importances_
    
    def predict_user(self, user, progress, assessments):
        """Predict for a user"""
        if not self.is_trained:
            self.train()
        
        # Extract features
        features = []
        
        # Education
        edu_map = {'High School': 0, 'Bachelor': 1, 'Master': 2, 'PhD': 3}
        features.append(edu_map.get(user.education_level, 0))
        
        # Style
        style_map = {'visual': 0, 'auditory': 1, 'reading': 2, 'kinesthetic': 3}
        features.append(style_map.get(user.learning_style, 0))
        
        # Study hours
        features.append(user.daily_study_time / 60 if user.daily_study_time else 1)
        
        # Completed
        completed = len([p for p in progress if p.status == 'completed']) if progress else 0
        features.append(completed)
        
        # Confidence
        avg_conf = np.mean([p.confidence_score for p in progress if p.confidence_score]) if progress else 50
        features.append(avg_conf)
        
        # Score
        avg_score = np.mean([a.score for a in assessments if a.score]) if assessments else 50
        features.append(avg_score)
        
        # Total hours
        total_hours = sum([p.time_spent for p in progress if p.time_spent]) / 3600 if progress else 10
        features.append(total_hours)
        
        # Streak
        features.append(user.streak_days or 0)
        
        # Target
        target_map = {'Beginner': 0, 'Intermediate': 1, 'Advanced': 2, 'Expert': 3}
        features.append(target_map.get(user.target_skill_level, 1))
        
        # Predict
        features = np.array(features).reshape(1, -1)
        scaled = self.scaler.transform(features)
        prediction = self.model.predict(scaled)[0]
        
        return np.clip(prediction, 0.1, 0.9)

def create_metrics_chart(metrics):
    """Create metrics visualization"""
    plt.figure(figsize=(10, 6))
    
    names = ['MSE', 'RMSE', 'MAE', 'R²']
    values = [metrics['mse'], metrics['rmse'], metrics['mae'], metrics['r2']]
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
    
    bars = plt.bar(names, values, color=colors)
    plt.title('ML Model Performance', fontweight='bold')
    plt.ylabel('Score')
    plt.grid(True, alpha=0.3, axis='y')
    
    for bar, val in zip(bars, values):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{val:.3f}', ha='center', va='bottom')
    
    plt.tight_layout()
    
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=100)
    buf.seek(0)
    plt.close()
    
    return base64.b64encode(buf.read()).decode('utf-8')

def create_importance_chart(feature_names, importance):
    """Create feature importance chart"""
    plt.figure(figsize=(10, 6))
    
    indices = np.argsort(importance)[::-1]
    sorted_names = [feature_names[i] for i in indices]
    sorted_imp = importance[indices]
    
    bars = plt.barh(range(len(sorted_names)), sorted_imp, color='#667eea')
    plt.yticks(range(len(sorted_names)), sorted_names)
    plt.xlabel('Importance')
    plt.title('Feature Importance', fontweight='bold')
    
    for i, (bar, imp) in enumerate(zip(bars, sorted_imp)):
        plt.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height()/2,
                f'{imp:.3f}', va='center', ha='left', fontsize=9)
    
    plt.tight_layout()
    
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=100)
    buf.seek(0)
    plt.close()
    
    return base64.b64encode(buf.read()).decode('utf-8')

# Create global instance
ml = SimpleML()