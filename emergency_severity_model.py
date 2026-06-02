"""
Emergency Severity Prediction Model
====================================
This script trains AI models to predict emergency severity (Low/Medium/High)
based on patient symptoms and vital signs.

Author: Smart Village Healthcare Project
Date: 2026
"""

# Import required libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================
# STEP 1: GENERATE SYNTHETIC DATASET
# ============================================

def generate_synthetic_data(num_samples=1000):
    """
    Generate realistic synthetic healthcare data for training.
    
    Features Explained:
    ------------------
    1. Age: Patient's age in years. Important because older patients 
       are at higher risk for severe conditions.
       
    2. Pregnancy Status: Whether patient is pregnant (Yes/No). 
       Pregnant women need special care and are at higher risk.
       
    3. Body Temperature: Body temperature in Celsius. 
       High fever (>38°C) indicates infection or serious condition.
       
    4. Pain Severity: Pain level (Low/Medium/High). 
       Severe pain often indicates serious conditions.
       
    5. Breathing Difficulty: Yes/No. 
       Breathing problems are life-threatening and indicate high risk.
       
    6. Heart Rate: Beats per minute. 
       Abnormal heart rate (too high or too low) indicates cardiac issues.
       
    7. Chest Pain: Yes/No. 
       Chest pain can indicate heart attack - very high risk.
       
    8. Dizziness: Yes/No. 
       Can indicate stroke, dehydration, or other serious conditions.
       
    9. Emergency Type: Type of emergency (Cardiac, Trauma, Respiratory, etc.).
       Different types have different risk levels.
       
    10. Fever: Yes/No. 
        Fever indicates infection or inflammation.
        
    Output:
    -------
    Emergency Severity: Low/Medium/High risk level based on all symptoms.
    """
    
    print("=" * 60)
    print("STEP 1: Generating Synthetic Dataset")
    print("=" * 60)
    
    # Set random seed for reproducibility
    np.random.seed(42)
    
    # Generate Age: Random between 5 and 90 years
    age = np.random.randint(5, 90, num_samples)
    
    # Generate Pregnancy Status: Only relevant for females aged 15-50
    pregnancy_status = []
    for a in age:
        if 15 <= a <= 50 and np.random.random() < 0.3:  # 30% chance for women in childbearing age
            pregnancy_status.append(np.random.choice(['Yes', 'No'], p=[0.2, 0.8]))
        else:
            pregnancy_status.append('No')
    
    # Generate Body Temperature: Normal is 36.5-37.5°C
    # Higher values indicate fever
    body_temp = np.random.normal(37.0, 1.5, num_samples)
    body_temp = np.clip(body_temp, 35.0, 42.0)  # Keep in realistic range
    
    # Generate Pain Severity
    pain_severity = np.random.choice(['Low', 'Medium', 'High'], 
                                     num_samples, 
                                     p=[0.4, 0.4, 0.2])
    
    # Generate Breathing Difficulty
    breathing_difficulty = np.random.choice(['Yes', 'No'], 
                                           num_samples, 
                                           p=[0.2, 0.8])
    
    # Generate Heart Rate: Normal is 60-100 bpm
    heart_rate = np.random.normal(75, 20, num_samples)
    heart_rate = np.clip(heart_rate, 40, 180)  # Keep in realistic range
    
    # Generate Chest Pain
    chest_pain = np.random.choice(['Yes', 'No'], 
                                  num_samples, 
                                  p=[0.15, 0.85])
    
    # Generate Dizziness
    dizziness = np.random.choice(['Yes', 'No'], 
                                num_samples, 
                                p=[0.25, 0.75])
    
    # Generate Emergency Type
    emergency_types = ['Cardiac', 'Respiratory', 'Trauma', 'Infection', 
                      'Neurological', 'Gastrointestinal', 'Other']
    emergency_type = np.random.choice(emergency_types, 
                                     num_samples, 
                                     p=[0.15, 0.15, 0.20, 0.15, 0.10, 0.15, 0.10])
    
    # Generate Fever (based on body temperature)
    fever = ['Yes' if temp > 37.5 else 'No' for temp in body_temp]
    
    # Create DataFrame
    data = pd.DataFrame({
        'Age': age,
        'Pregnancy_Status': pregnancy_status,
        'Body_Temperature': body_temp,
        'Pain_Severity': pain_severity,
        'Breathing_Difficulty': breathing_difficulty,
        'Heart_Rate': heart_rate,
        'Chest_Pain': chest_pain,
        'Dizziness': dizziness,
        'Emergency_Type': emergency_type,
        'Fever': fever
    })
    
    # Generate Emergency Severity based on features
    # This is a simplified rule-based approach for synthetic data
    severity = []
    for i in range(num_samples):
        risk_score = 0
        
        # Age factor
        if data.loc[i, 'Age'] > 65:
            risk_score += 2
        elif data.loc[i, 'Age'] > 45:
            risk_score += 1
            
        # Pregnancy factor
        if data.loc[i, 'Pregnancy_Status'] == 'Yes':
            risk_score += 2
            
        # Temperature factor
        if data.loc[i, 'Body_Temperature'] > 39.0:
            risk_score += 3
        elif data.loc[i, 'Body_Temperature'] > 38.0:
            risk_score += 2
        elif data.loc[i, 'Body_Temperature'] > 37.5:
            risk_score += 1
            
        # Pain severity
        if data.loc[i, 'Pain_Severity'] == 'High':
            risk_score += 3
        elif data.loc[i, 'Pain_Severity'] == 'Medium':
            risk_score += 2
        elif data.loc[i, 'Pain_Severity'] == 'Low':
            risk_score += 1
            
        # Breathing difficulty - critical
        if data.loc[i, 'Breathing_Difficulty'] == 'Yes':
            risk_score += 4
            
        # Heart rate
        if data.loc[i, 'Heart_Rate'] > 120 or data.loc[i, 'Heart_Rate'] < 50:
            risk_score += 3
        elif data.loc[i, 'Heart_Rate'] > 100 or data.loc[i, 'Heart_Rate'] < 60:
            risk_score += 2
            
        # Chest pain - critical
        if data.loc[i, 'Chest_Pain'] == 'Yes':
            risk_score += 4
            
        # Dizziness
        if data.loc[i, 'Dizziness'] == 'Yes':
            risk_score += 2
            
        # Emergency type
        high_risk_types = ['Cardiac', 'Neurological', 'Respiratory']
        if data.loc[i, 'Emergency_Type'] in high_risk_types:
            risk_score += 2
            
        # Determine severity based on risk score
        if risk_score >= 10:
            severity.append('High')
        elif risk_score >= 5:
            severity.append('Medium')
        else:
            severity.append('Low')
    
    data['Emergency_Severity'] = severity
    
    # Save to CSV
    data.to_csv('emergency_data.csv', index=False)
    print(f"✓ Generated {num_samples} records")
    print(f"✓ Dataset saved to 'emergency_data.csv'")
    print(f"\nDataset Shape: {data.shape}")
    print(f"\nSeverity Distribution:")
    print(data['Emergency_Severity'].value_counts())
    print(f"\nFirst 5 rows of dataset:")
    print(data.head())
    
    return data

# ============================================
# STEP 2: PREPROCESS DATA
# ============================================

def preprocess_data(data):
    """
    Preprocess the data by converting categorical variables to numbers.
    
    Machine learning models can only understand numbers, not text.
    We use LabelEncoder to convert:
    - 'Yes'/'No' → 1/0
    - 'Low'/'Medium'/'High' → 0/1/2
    - Emergency types → numbers
    """
    
    print("\n" + "=" * 60)
    print("STEP 2: Preprocessing Data")
    print("=" * 60)
    
    # Make a copy to avoid modifying original data
    df = data.copy()
    
    # Initialize LabelEncoder
    le = LabelEncoder()
    
    # List of categorical columns to encode
    categorical_columns = [
        'Pregnancy_Status',
        'Pain_Severity',
        'Breathing_Difficulty',
        'Chest_Pain',
        'Dizziness',
        'Emergency_Type',
        'Fever',
        'Emergency_Severity'
    ]
    
    # Encode each categorical column
    print("\nEncoding categorical variables:")
    for col in categorical_columns:
        df[col] = le.fit_transform(df[col])
        print(f"  ✓ {col}: {dict(zip(le.classes_, le.transform(le.classes_)))}")
    
    # Separate features (X) and target (y)
    # X = all columns except Emergency_Severity
    # y = Emergency_Severity column
    X = df.drop('Emergency_Severity', axis=1)
    y = df['Emergency_Severity']
    
    print(f"\n✓ Features shape: {X.shape}")
    print(f"✓ Target shape: {y.shape}")
    print(f"\nFeature names: {list(X.columns)}")
    
    return X, y, df

# ============================================
# STEP 3: SPLIT DATA INTO TRAIN AND TEST SETS
# ============================================

def split_data(X, y, test_size=0.2, random_state=42):
    """
    Split data into training and testing sets.
    
    Training set (80%): Used to train the model
    Testing set (20%): Used to evaluate how well the model performs
    """
    
    print("\n" + "=" * 60)
    print("STEP 3: Splitting Data into Train and Test Sets")
    print("=" * 60)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    print(f"✓ Training set size: {X_train.shape[0]} samples ({(1-test_size)*100}%)")
    print(f"✓ Testing set size: {X_test.shape[0]} samples ({test_size*100}%)")
    
    return X_train, X_test, y_train, y_test

# ============================================
# STEP 4: TRAIN DECISION TREE MODEL
# ============================================

def train_decision_tree(X_train, y_train):
    """
    Train a Decision Tree classifier.
    
    Decision Tree: Like a flowchart that asks yes/no questions
    to make predictions. Easy to understand and interpret.
    """
    
    print("\n" + "=" * 60)
    print("STEP 4: Training Decision Tree Model")
    print("=" * 60)
    
    # Create Decision Tree model
    dt_model = DecisionTreeClassifier(
        random_state=42,
        max_depth=10,  # Limit depth to prevent overfitting
        min_samples_split=5  # Minimum samples required to split
    )
    
    # Train the model
    dt_model.fit(X_train, y_train)
    
    print("✓ Decision Tree model trained successfully")
    print(f"✓ Tree depth: {dt_model.get_depth()}")
    print(f"✓ Number of leaves: {dt_model.get_n_leaves()}")
    
    return dt_model

# ============================================
# STEP 5: TRAIN RANDOM FOREST MODEL
# ============================================

def train_random_forest(X_train, y_train):
    """
    Train a Random Forest classifier.
    
    Random Forest: Creates multiple decision trees and combines
    their predictions. More accurate than a single decision tree.
    """
    
    print("\n" + "=" * 60)
    print("STEP 5: Training Random Forest Model")
    print("=" * 60)
    
    # Create Random Forest model
    rf_model = RandomForestClassifier(
        n_estimators=100,  # Number of trees in the forest
        random_state=42,
        max_depth=10,
        min_samples_split=5
    )
    
    # Train the model
    rf_model.fit(X_train, y_train)
    
    print("✓ Random Forest model trained successfully")
    print(f"✓ Number of trees: {rf_model.n_estimators}")
    
    return rf_model

# ============================================
# STEP 6: EVALUATE MODELS
# ============================================

def evaluate_model(model, X_test, y_test, model_name):
    """
    Evaluate model performance using accuracy and confusion matrix.
    
    Accuracy: Percentage of correct predictions
    Confusion Matrix: Shows detailed performance for each class
    """
    
    print("\n" + "=" * 60)
    print(f"STEP 6: Evaluating {model_name}")
    print("=" * 60)
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Calculate accuracy
    accuracy = accuracy_score(y_test, y_pred)
    print(f"✓ Accuracy: {accuracy * 100:.2f}%")
    
    # Generate confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    
    # Print confusion matrix
    print(f"\nConfusion Matrix:")
    print("  Rows = Actual values")
    print("  Columns = Predicted values")
    print("  0 = Low Risk, 1 = Medium Risk, 2 = High Risk")
    print(cm)
    
    # Print classification report
    print(f"\nDetailed Classification Report:")
    print(classification_report(y_test, y_pred, 
                               target_names=['Low Risk', 'Medium Risk', 'High Risk']))
    
    # Plot confusion matrix
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Low', 'Medium', 'High'],
                yticklabels=['Low', 'Medium', 'High'])
    plt.title(f'Confusion Matrix - {model_name}')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.savefig(f'confusion_matrix_{model_name.lower().replace(" ", "_")}.png')
    print(f"✓ Confusion matrix plot saved")
    
    return accuracy, y_pred

# ============================================
# STEP 7: SAVE TRAINED MODELS
# ============================================

def save_model(model, filename):
    """
    Save the trained model to disk for later use.
    
    This allows us to load the model later without retraining.
    """
    
    print(f"\n✓ Saving model to '{filename}'")
    joblib.dump(model, filename)
    print(f"✓ Model saved successfully")

# ============================================
# STEP 8: FUNCTION TO MAKE PREDICTIONS ON NEW DATA
# ============================================

def predict_emergency_severity(model, new_data, label_encoders):
    """
    Make predictions on new patient data.
    
    Args:
        model: Trained model
        new_data: Dictionary with patient symptoms
        label_encoders: Dictionary of fitted label encoders
    
    Returns:
        Predicted severity level
    """
    
    print("\n" + "=" * 60)
    print("Making Prediction on New Patient Data")
    print("=" * 60)
    
    # Convert dictionary to DataFrame
    df = pd.DataFrame([new_data])
    
    # Encode categorical variables using the same encoders
    for col, le in label_encoders.items():
        if col in df.columns:
            df[col] = le.transform(df[col])
    
    # Make prediction
    prediction = model.predict(df)
    
    # Decode the prediction
    severity_map = {0: 'Low Risk', 1: 'Medium Risk', 2: 'High Risk'}
    predicted_severity = severity_map[prediction[0]]
    
    print(f"Input Data:")
    for key, value in new_data.items():
        print(f"  {key}: {value}")
    
    print(f"\nPredicted Emergency Severity: {predicted_severity}")
    
    return predicted_severity

# ============================================
# MAIN FUNCTION
# ============================================

def main():
    """
    Main function to run the entire pipeline.
    """
    
    print("\n" + "=" * 60)
    print("EMERGENCY SEVERITY PREDICTION MODEL")
    print("AI-Powered Smart Village Healthcare System")
    print("=" * 60)
    
    # Step 1: Generate synthetic data
    data = generate_synthetic_data(num_samples=1000)
    
    # Step 2: Preprocess data
    X, y, processed_data = preprocess_data(data)
    
    # Store label encoders for later use
    label_encoders = {}
    categorical_columns = [
        'Pregnancy_Status', 'Pain_Severity', 'Breathing_Difficulty',
        'Chest_Pain', 'Dizziness', 'Emergency_Type', 'Fever'
    ]
    le = LabelEncoder()
    for col in categorical_columns:
        label_encoders[col] = LabelEncoder()
        label_encoders[col].fit(data[col])
    
    # Step 3: Split data
    X_train, X_test, y_train, y_test = split_data(X, y)
    
    # Step 4: Train Decision Tree
    dt_model = train_decision_tree(X_train, y_train)
    
    # Step 5: Train Random Forest
    rf_model = train_random_forest(X_train, y_train)
    
    # Step 6: Evaluate both models
    dt_accuracy, _ = evaluate_model(dt_model, X_test, y_test, "Decision Tree")
    rf_accuracy, _ = evaluate_model(rf_model, X_test, y_test, "Random Forest")
    
    # Compare accuracies
    print("\n" + "=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)
    print(f"Decision Tree Accuracy: {dt_accuracy * 100:.2f}%")
    print(f"Random Forest Accuracy: {rf_accuracy * 100:.2f}%")
    
    if rf_accuracy > dt_accuracy:
        print(f"\n✓ Random Forest performs better by {(rf_accuracy - dt_accuracy) * 100:.2f}%")
        best_model = rf_model
        best_model_name = "Random Forest"
    else:
        print(f"\n✓ Decision Tree performs better by {(dt_accuracy - rf_accuracy) * 100:.2f}%")
        best_model = dt_model
        best_model_name = "Decision Tree"
    
    # Step 7: Save the best model
    save_model(best_model, 'best_emergency_model.pkl')
    save_model(dt_model, 'decision_tree_model.pkl')
    save_model(rf_model, 'random_forest_model.pkl')
    save_model(label_encoders, 'label_encoders.pkl')
    
    # Step 8: Example prediction
    print("\n" + "=" * 60)
    print("EXAMPLE PREDICTION")
    print("=" * 60)
    
    # Example patient data
    example_patient = {
        'Age': 45,
        'Pregnancy_Status': 'No',
        'Body_Temperature': 38.5,
        'Pain_Severity': 'Medium',
        'Breathing_Difficulty': 'Yes',
        'Heart_Rate': 110,
        'Chest_Pain': 'No',
        'Dizziness': 'Yes',
        'Emergency_Type': 'Respiratory',
        'Fever': 'Yes'
    }
    
    predicted_severity = predict_emergency_severity(best_model, example_patient, label_encoders)
    
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE!")
    print("=" * 60)
    print(f"Best Model: {best_model_name}")
    print(f"Best Accuracy: {max(dt_accuracy, rf_accuracy) * 100:.2f}%")
    print("\nFiles Generated:")
    print("  - emergency_data.csv (synthetic dataset)")
    print("  - best_emergency_model.pkl (best trained model)")
    print("  - decision_tree_model.pkl (decision tree model)")
    print("  - random_forest_model.pkl (random forest model)")
    print("  - label_encoders.pkl (encoders for new data)")
    print("  - confusion_matrix_*.png (evaluation plots)")
    print("=" * 60)

# Run the main function
if __name__ == "__main__":
    main()
