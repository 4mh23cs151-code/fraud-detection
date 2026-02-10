import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_curve, auc
from imblearn.over_sampling import SMOTE
import matplotlib.pyplot as plt
import seaborn as sns

def train_and_evaluate(file_path):
    print("Loading dataset...")
    df = pd.read_csv(file_path)
    
    # Preprocessing
    print("Preprocessing data...")
    # Amount has outliers, so RobustScaler is a good choice
    amount_scaler = RobustScaler()
    time_scaler = RobustScaler()
    
    df['scaled_amount'] = amount_scaler.fit_transform(df['Amount'].values.reshape(-1,1))
    df['scaled_time'] = time_scaler.fit_transform(df['Time'].values.reshape(-1,1))
    
    # Drop original Time and Amount columns
    df.drop(['Time','Amount'], axis=1, inplace=True)
    
    # Move scaled columns to front
    scaled_amount = df['scaled_amount']
    scaled_time = df['scaled_time']
    df.drop(['scaled_amount', 'scaled_time'], axis=1, inplace=True)
    df.insert(0, 'scaled_amount', scaled_amount)
    df.insert(1, 'scaled_time', scaled_time)
    
    # Splitting data
    X = df.drop('Class', axis=1)
    y = df['Class']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    print("\nHandling class imbalance with SMOTE...")
    sm = SMOTE(sampling_strategy='minority', random_state=42)
    X_train_res, y_train_res = sm.fit_resample(X_train, y_train)
    
    print("Original training shape:", y_train.value_counts().to_dict())
    print("Resampled training shape:", y_train_res.value_counts().to_dict())
    
    # Model Training
    print("\nTraining RandomForest model...")
    clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    clf.fit(X_train_res, y_train_res)
    
    # Statistics for UI
    importances = clf.feature_importances_
    feat_importances = pd.Series(importances, index=X.columns).sort_values(ascending=False)
    joblib.dump(feat_importances.to_dict(), 'feature_importance.joblib')
    
    # Evaluation
    print("\nEvaluating model...")
    y_pred = clf.predict(X_test)
    y_probs = clf.predict_proba(X_test)[:, 1]
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # Precision-Recall Curve
    precision, recall, _ = precision_recall_curve(y_test, y_probs)
    pr_auc = auc(recall, precision)
    print(f"\nPrecision-Recall AUC: {pr_auc:.4f}")
    
    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, label=f'PR Curve (AUC = {pr_auc:.4f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.legend()
    plt.savefig('pr_curve.png')
    
    # Save model and scalers
    print("\nSaving model and scalers...")
    joblib.dump(clf, 'model.joblib')
    joblib.dump(amount_scaler, 'amount_scaler.joblib')
    joblib.dump(time_scaler, 'time_scaler.joblib')
    joblib.dump(X.columns.tolist(), 'columns.joblib')
    print("Model and scalers saved successfully.")

if __name__ == "__main__":
    train_and_evaluate('c:/fraud-detection/creditcard.csv')
