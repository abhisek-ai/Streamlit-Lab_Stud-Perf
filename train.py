"""
Student Performance Model Training for Streamlit Lab
Trains a simple binary classifier with 4 features
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix
import pickle
from pathlib import Path

def generate_student_data(n_samples=800):
    """Generate realistic synthetic student data"""
    np.random.seed(42)
    
    data = []
    for _ in range(n_samples):
        # Generate correlated features for more realistic data
        base_performance = np.random.uniform(0, 1)
        
        # Features with some correlation to base performance
        study_hours = np.clip(base_performance * 15 + np.random.normal(0, 3), 0, 20)
        attendance = np.clip(base_performance * 80 + np.random.normal(0, 15), 0, 100)
        assignments = np.clip(base_performance * 8 + np.random.normal(0, 2), 0, 10)
        previous_score = np.clip(base_performance * 70 + np.random.normal(0, 20), 0, 100)
        
        # Determine pass/fail with some noise
        weighted_score = (study_hours * 2.5 + 
                         attendance * 0.3 + 
                         assignments * 3.5 + 
                         previous_score * 0.25)
        
        # Add some randomness to make it more realistic
        threshold = 55 + np.random.normal(0, 5)
        pass_fail = 1 if weighted_score > threshold else 0
        
        data.append({
            'study_hours': round(study_hours, 1),
            'attendance': round(attendance, 1),
            'assignments': round(assignments, 1),
            'previous_score': round(previous_score, 1),
            'pass_fail': pass_fail
        })
    
    return pd.DataFrame(data)

def train_model():
    """Train and save the student performance model"""
    print("\n" + "="*50)
    print("📚 STUDENT PERFORMANCE MODEL TRAINING")
    print("="*50)
    
    # Generate dataset
    print("\n1️⃣ Generating student dataset...")
    df = generate_student_data(800)
    print(f"   ✓ Created {len(df)} student records")
    print(f"   ✓ Pass rate: {df['pass_fail'].mean():.1%}")
    
    # Show sample data
    print("\n   Sample data:")
    print(df.head())
    
    # Prepare features
    print("\n2️⃣ Preparing features...")
    features = ['study_hours', 'attendance', 'assignments', 'previous_score']
    X = df[features]
    y = df['pass_fail']
    
    # Split data
    print("\n3️⃣ Splitting into train/test sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"   ✓ Training: {len(X_train)} samples")
    print(f"   ✓ Testing: {len(X_test)} samples")
    
    # Scale features
    print("\n4️⃣ Scaling features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    print("   ✓ Features normalized with StandardScaler")
    
    # Train model
    print("\n5️⃣ Training Logistic Regression model...")
    model = LogisticRegression(
        random_state=42,
        max_iter=1000,
        class_weight='balanced'  # Handle any class imbalance
    )
    model.fit(X_train_scaled, y_train)
    print("   ✓ Model training complete")
    
    # Evaluate model
    print("\n6️⃣ Evaluating model performance...")
    train_accuracy = accuracy_score(y_train, model.predict(X_train_scaled))
    test_accuracy = accuracy_score(y_test, model.predict(X_test_scaled))
    
    print(f"   ✓ Training Accuracy: {train_accuracy:.1%}")
    print(f"   ✓ Testing Accuracy: {test_accuracy:.1%}")
    
    # Confusion matrix
    cm = confusion_matrix(y_test, model.predict(X_test_scaled))
    print(f"\n   Confusion Matrix:")
    print(f"   True Fail, Predicted Fail: {cm[0,0]}")
    print(f"   True Fail, Predicted Pass: {cm[0,1]}")
    print(f"   True Pass, Predicted Fail: {cm[1,0]}")
    print(f"   True Pass, Predicted Pass: {cm[1,1]}")
    
    # Feature importance
    print("\n7️⃣ Feature Importance (Coefficients):")
    for feature, coef in zip(features, model.coef_[0]):
        print(f"   - {feature}: {coef:.3f}")
    
    # Save model and scaler
    print("\n8️⃣ Saving model files...")
    model_dir = Path('Streamlit_Labs') / 'model'
    model_dir.mkdir(parents=True, exist_ok=True)
    
    # Save model
    model_path = model_dir / 'student_model.pkl'
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"   ✓ Model saved to {model_path}")
    
    # Save scaler
    scaler_path = model_dir / 'student_scaler.pkl'
    with open(scaler_path, 'wb') as f:
        pickle.dump(scaler, f)
    print(f"   ✓ Scaler saved to {scaler_path}")
    
    # Test prediction
    print("\n9️⃣ Testing with sample prediction...")
    sample = X_test.iloc[0:1]
    sample_scaled = scaler.transform(sample)
    prediction = model.predict(sample_scaled)[0]
    probability = model.predict_proba(sample_scaled)[0]
    
    print(f"\n   Sample input:")
    for feature in features:
        print(f"   - {feature}: {sample.iloc[0][feature]}")
    print(f"\n   Prediction: {'PASS' if prediction == 1 else 'FAIL'}")
    print(f"   Confidence: {max(probability)*100:.1f}%")
    
    # Save sample test files
    print("\n🔟 Creating sample test files...")
    data_dir = Path('Streamlit_Labs') / 'data'
    data_dir.mkdir(parents=True, exist_ok=True)
    
    # Good student example
    good_student = {
        "student_data": {
            "study_hours": 12.5,
            "attendance": 88.0,
            "assignments": 8.5,
            "previous_score": 78.0
        }
    }
    
    # Struggling student example
    poor_student = {
        "student_data": {
            "study_hours": 3.0,
            "attendance": 55.0,
            "assignments": 3.5,
            "previous_score": 42.0
        }
    }
    
    # Average student example
    avg_student = {
        "student_data": {
            "study_hours": 7.0,
            "attendance": 72.0,
            "assignments": 6.0,
            "previous_score": 65.0
        }
    }
    
    import json
    
    with open(data_dir / 'test.json', 'w') as f:
        json.dump(good_student, f, indent=4)
    print(f"   ✓ Created test.json (good student)")
    
    with open(data_dir / 'test_poor.json', 'w') as f:
        json.dump(poor_student, f, indent=4)
    print(f"   ✓ Created test_poor.json (struggling student)")
    
    with open(data_dir / 'test_avg.json', 'w') as f:
        json.dump(avg_student, f, indent=4)
    print(f"   ✓ Created test_avg.json (average student)")
    
    print("\n" + "="*50)
    print("✅ TRAINING COMPLETE!")
    print("="*50)
    print("\n📌 Next Steps:")
    print("1. Navigate to Streamlit_Labs/src/")
    print("2. Run: streamlit run Dashboard.py")
    print("3. Upload any test JSON file from data/ folder")
    print("\n💡 The model and test files are ready to use!")

if __name__ == "__main__":
    train_model()