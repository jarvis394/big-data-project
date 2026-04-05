import os
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

def train_model():
    data_dir = os.path.join(os.path.dirname(__file__), "data")
    dataset_path = os.path.join(data_dir, "ml_dataset.csv")
    
    if not os.path.exists(dataset_path):
        raise FileNotFoundError("Dataset not found. Run preprocess.py first.")
        
    print("Loading prepared dataset...")
    df = pd.read_csv(dataset_path, index_col=0, parse_dates=True)
    
    # Define features and target
    features = ['oil_price', 'event_count', 'avg_tone', 'avg_goldstein', 'oil_return_1d', 'oil_return_3d']
    X = df[features]
    y = df['target']
    
    # Chronological Train-Test Split (last 20% for testing to prevent look-ahead bias)
    split_idx = int(len(df) * 0.8)
    
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    
    print(f"Training on {len(X_train)} samples, testing on {len(X_test)} samples.")
    
    # Train Random Forest Classifier
    clf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
    clf.fit(X_train, y_train)
    
    # Evaluate
    y_pred = clf.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print("\n--- Model Evaluation ---")
    print(f"Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # Feature Importance
    print("\nFeature Importances:")
    importances = pd.Series(clf.feature_importances_, index=features).sort_values(ascending=False)
    for feat, imp in importances.items():
        print(f"  {feat}: {imp:.4f}")
        
    # Save Model
    model_dir = os.path.join(os.path.dirname(__file__), "models")
    os.makedirs(model_dir, exist_ok=True)
    
    model_path = os.path.join(model_dir, "rf_classifier.joblib")
    joblib.dump(clf, model_path)
    print(f"\nModel saved to {model_path}")

if __name__ == "__main__":
    train_model()
