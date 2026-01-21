import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings
warnings.filterwarnings('ignore')

def create_sample_dataset():
    """Create a sample telecom dataset for demonstration"""
    print("📊 Creating sample dataset...")
    np.random.seed(42)
    n_samples = 1000
    
    # Generate realistic telecom data
    data = {
        'Customer ID': [f'CUST{i:04d}' for i in range(n_samples)],
        'Tenure in Months': np.random.randint(1, 72, n_samples),
        'Monthly Charge': np.random.uniform(20, 120, n_samples),
        'Total Charges': np.random.uniform(50, 5000, n_samples),
        'Age': np.random.randint(18, 80, n_samples),
        'Number of Dependents': np.random.randint(0, 5, n_samples),
        'Avg Monthly GB Download': np.random.uniform(0, 500, n_samples),
        'Contract': np.random.choice(['Month-to-Month', 'One Year', 'Two Year'], n_samples, p=[0.4, 0.3, 0.3]),
        'Internet Type': np.random.choice(['Fiber Optic', 'DSL', 'No Service'], n_samples, p=[0.6, 0.3, 0.1]),
        'Payment Method': np.random.choice(['Electronic Check', 'Mailed Check', 'Bank Transfer', 'Credit Card'], n_samples),
        'Offer': np.random.choice(['Offer A', 'Offer B', 'Offer C', 'No Offer'], n_samples),
        'Online Security': np.random.choice(['Yes', 'No', 'No Service'], n_samples, p=[0.4, 0.5, 0.1]),
        'Online Backup': np.random.choice(['Yes', 'No', 'No Service'], n_samples, p=[0.3, 0.6, 0.1]),
        'Device Protection Plan': np.random.choice(['Yes', 'No', 'No Service'], n_samples, p=[0.3, 0.6, 0.1]),
        'Premium Tech Support': np.random.choice(['Yes', 'No', 'No Service'], n_samples, p=[0.2, 0.7, 0.1]),
        'Streaming TV': np.random.choice(['Yes', 'No', 'No Service'], n_samples, p=[0.5, 0.4, 0.1]),
        'Streaming Movies': np.random.choice(['Yes', 'No', 'No Service'], n_samples, p=[0.5, 0.4, 0.1]),
        'Streaming Music': np.random.choice(['Yes', 'No', 'No Service'], n_samples, p=[0.4, 0.5, 0.1]),
        'Unlimited Data': np.random.choice(['Yes', 'No'], n_samples, p=[0.7, 0.3]),
        'Paperless Billing': np.random.choice(['Yes', 'No'], n_samples, p=[0.6, 0.4]),
        'Gender': np.random.choice(['Male', 'Female'], n_samples),
        'Married': np.random.choice(['Yes', 'No'], n_samples),
    }
    
    # Create target variable with realistic churn pattern
    df = pd.DataFrame(data)
    
    # Simulate churn based on features
    churn_prob = (
        (df['Tenure in Months'] < 12) * 0.3 +
        (df['Contract'] == 'Month-to-Month') * 0.4 +
        (df['Monthly Charge'] > 80) * 0.2 +
        (df['Online Security'] == 'No') * 0.1 +
        np.random.normal(0, 0.1, n_samples)
    )
    
    churn_prob = np.clip(churn_prob, 0, 1)
    df['Customer Status'] = np.where(churn_prob > 0.5, 'Churned', 'Stayed')
    
    # Add some 'Joined' customers
    joined_idx = np.random.choice(df.index, size=int(n_samples * 0.05), replace=False)
    df.loc[joined_idx, 'Customer Status'] = 'Joined'
    
    return df

def train_churn_model():
    """Main function to train the churn prediction model"""
    print("🚀 Starting Telecom Churn Model Training...")
    print("="*60)
    
    # Load or create dataset
    data_file = 'data/telecom_customer_churn.csv'
    if os.path.exists(data_file):
        print(f"📁 Loading dataset from {data_file}")
        churn_df = pd.read_csv(data_file)
    else:
        print("📝 Creating sample dataset (real data not found)")
        churn_df = create_sample_dataset()
        # Save sample data for future use
        os.makedirs('data', exist_ok=True)
        churn_df.to_csv(data_file, index=False)
        print(f"💾 Sample dataset saved to {data_file}")
    
    # Display basic info
    print(f"\n📊 Dataset Info:")
    print(f"   Shape: {churn_df.shape}")
    print(f"   Columns: {len(churn_df.columns)}")
    print(f"   Memory: {churn_df.memory_usage().sum() / 1024**2:.2f} MB")
    
    # Display churn distribution
    print(f"\n📈 Churn Distribution:")
    status_counts = churn_df['Customer Status'].value_counts()
    for status, count in status_counts.items():
        percentage = (count / len(churn_df)) * 100
        print(f"   {status}: {count} ({percentage:.1f}%)")
    
    # Data Preprocessing
    print("\n🔧 Step 1: Data Preprocessing")
    print("-"*40)
    
    # Create target variable
    churn_df['IsChurned'] = churn_df['Customer Status'].map({'Churned': 1, 'Stayed': 0})
    
    # Remove 'Joined' customers (not relevant for prediction)
    initial_shape = churn_df.shape
    churn_df = churn_df[churn_df['Customer Status'] != 'Joined']
    removed_count = initial_shape[0] - churn_df.shape[0]
    print(f"   Removed {removed_count} 'Joined' customers")
    
    # Drop unnecessary columns
    columns_to_drop = ['Customer ID', 'Customer Status']
    if 'Churn Category' in churn_df.columns:
        columns_to_drop.append('Churn Category')
    if 'Churn Reason' in churn_df.columns:
        columns_to_drop.append('Churn Reason')
    
    churn_df = churn_df.drop(columns=columns_to_drop)
    print(f"   Dropped columns: {columns_to_drop}")
    
    # Handle missing values
    print(f"\n🔧 Step 2: Handling Missing Values")
    print("-"*40)
    
    missing_before = churn_df.isnull().sum().sum()
    if missing_before > 0:
        print(f"   Missing values before: {missing_before}")
        
        # Fill numerical missing values with median
        numerical_cols = churn_df.select_dtypes(include=['int64', 'float64']).columns
        for col in numerical_cols:
            if churn_df[col].isnull().sum() > 0:
                churn_df[col] = churn_df[col].fillna(churn_df[col].median())
        
        # Fill categorical missing values
        categorical_cols = churn_df.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            if churn_df[col].isnull().sum() > 0:
                # Fill with mode (most frequent value)
                mode_value = churn_df[col].mode()[0]
                churn_df[col] = churn_df[col].fillna(mode_value)
        
        missing_after = churn_df.isnull().sum().sum()
        print(f"   Missing values after: {missing_after}")
    else:
        print("   No missing values found")
    
    # Feature Engineering
    print(f"\n🔧 Step 3: Feature Engineering")
    print("-"*40)
    
    # One-hot encode categorical variables
    categorical_cols = churn_df.select_dtypes(include=['object']).columns
    
    if len(categorical_cols) > 0:
        print(f"   Encoding {len(categorical_cols)} categorical columns...")
        churn_df = pd.get_dummies(churn_df, columns=categorical_cols, drop_first=True, dtype=int)
        print(f"   New shape after encoding: {churn_df.shape}")
        print(f"   Total features: {len(churn_df.columns) - 1}")  # excluding target
    
    # Prepare features and target
    X = churn_df.drop('IsChurned', axis=1)
    y = churn_df['IsChurned']
    
    print(f"\n🔧 Step 4: Data Splitting")
    print("-"*40)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"   Training set: {X_train.shape[0]} samples")
    print(f"   Testing set: {X_test.shape[0]} samples")
    print(f"   Churn rate in train: {y_train.mean():.3f}")
    print(f"   Churn rate in test: {y_test.mean():.3f}")
    
    # Scale features
    print(f"\n🔧 Step 5: Feature Scaling")
    print("-"*40)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print("   Features scaled using StandardScaler")
    
    # Train Model
    print(f"\n🤖 Step 6: Model Training")
    print("-"*40)
    
    # Use SVC with probability estimates
    svc_model = SVC(
        kernel='rbf',
        C=1.0,
        gamma='scale',
        probability=True,
        random_state=42,
        class_weight='balanced'
    )
    
    print("   Training Support Vector Classifier...")
    svc_model.fit(X_train_scaled, y_train)
    
    # Make predictions
    y_pred = svc_model.predict(X_test_scaled)
    y_pred_proba = svc_model.predict_proba(X_test_scaled)[:, 1]
    
    # Evaluate Model
    print(f"\n📊 Step 7: Model Evaluation")
    print("-"*40)
    
    accuracy = accuracy_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    
    print(f"   Accuracy: {accuracy:.4f}")
    print(f"   ROC AUC: {roc_auc:.4f}")
    print(f"\n   Classification Report:")
    print(classification_report(y_test, y_pred, target_names=['Stayed', 'Churned']))
    
    # Save Model and Artifacts
    print(f"\n💾 Step 8: Saving Model")
    print("-"*40)
    
    os.makedirs('models', exist_ok=True)
    
    # Save model
    model_path = 'models/svc_model.pkl'
    joblib.dump(svc_model, model_path)
    print(f"   Model saved to: {model_path}")
    
    # Save scaler
    scaler_path = 'models/scaler.pkl'
    joblib.dump(scaler, scaler_path)
    print(f"   Scaler saved to: {scaler_path}")
    
    # Save feature names
    feature_path = 'models/feature_names.pkl'
    joblib.dump(X.columns.tolist(), feature_path)
    print(f"   Feature names saved to: {feature_path}")
    
    # Generate Visualizations
    print(f"\n🎨 Step 9: Generating Visualizations")
    print("-"*40)
    
    os.makedirs('static/images', exist_ok=True)
    generate_visualizations(y_test, y_pred, y_pred_proba, churn_df['IsChurned'].value_counts())
    
    print("\n✅ Model Training Complete!")
    print("="*60)
    
    return {
        'accuracy': accuracy,
        'roc_auc': roc_auc,
        'model_path': model_path,
        'scaler_path': scaler_path,
        'feature_path': feature_path,
        'data_shape': churn_df.shape,
        'n_features': X.shape[1],
        'training_samples': X_train.shape[0],
        'testing_samples': X_test.shape[0]
    }

def generate_visualizations(y_test, y_pred, y_pred_proba, class_distribution):
    """Generate and save model performance visualizations"""
    try:
        # Set style
        plt.style.use('default')
        sns.set_palette("husl")
        
        # 1. Confusion Matrix
        plt.figure(figsize=(10, 8))
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=['Stayed', 'Churned'], 
                    yticklabels=['Stayed', 'Churned'],
                    cbar_kws={'label': 'Count'})
        plt.title('Confusion Matrix - Customer Churn Prediction', fontsize=16, fontweight='bold', pad=20)
        plt.ylabel('Actual Label', fontsize=14)
        plt.xlabel('Predicted Label', fontsize=14)
        plt.tight_layout()
        plt.savefig('static/images/confusion_matrix.png', dpi=120, bbox_inches='tight', facecolor='white')
        plt.close()
        print("   ✓ Confusion matrix saved")
        
        # 2. Class Distribution
        plt.figure(figsize=(10, 6))
        colors = ['#4CAF50', '#F44336']
        plt.pie(class_distribution.values, 
                labels=['Stayed', 'Churned'], 
                colors=colors, 
                autopct='%1.1f%%', 
                startangle=90,
                explode=(0.05, 0.05),
                shadow=True)
        plt.title('Customer Churn Distribution', fontsize=16, fontweight='bold', pad=20)
        plt.savefig('static/images/class_distribution.png', dpi=120, bbox_inches='tight', facecolor='white')
        plt.close()
        print("   ✓ Class distribution saved")
        
        # 3. Prediction Probabilities Distribution
        plt.figure(figsize=(12, 6))
        
        plt.subplot(1, 2, 1)
        plt.hist(y_pred_proba[y_test == 0], bins=30, alpha=0.7, label='Stayed', color='green')
        plt.xlabel('Predicted Probability of Churn', fontsize=12)
        plt.ylabel('Count', fontsize=12)
        plt.title('Stayed Customers', fontsize=14)
        plt.grid(True, alpha=0.3)
        plt.legend()
        
        plt.subplot(1, 2, 2)
        plt.hist(y_pred_proba[y_test == 1], bins=30, alpha=0.7, label='Churned', color='red')
        plt.xlabel('Predicted Probability of Churn', fontsize=12)
        plt.ylabel('Count', fontsize=12)
        plt.title('Churned Customers', fontsize=14)
        plt.grid(True, alpha=0.3)
        plt.legend()
        
        plt.suptitle('Distribution of Prediction Probabilities', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig('static/images/probability_distribution.png', dpi=120, bbox_inches='tight', facecolor='white')
        plt.close()
        print("   ✓ Probability distribution saved")
        
        # 4. ROC Curve (optional)
        from sklearn.metrics import roc_curve
        fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc_score(y_test, y_pred_proba):.2f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title('Receiver Operating Characteristic (ROC) Curve', fontsize=14, fontweight='bold')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('static/images/roc_curve.png', dpi=120, bbox_inches='tight', facecolor='white')
        plt.close()
        print("   ✓ ROC curve saved")
        
        print("   📁 All visualizations saved to: static/images/")
        
    except Exception as e:
        print(f"   ⚠️ Visualization error: {e}")

if __name__ == "__main__":
    train_churn_model()