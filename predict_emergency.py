"""
Emergency Severity Prediction Function
=======================================
This module provides a standalone function to predict emergency severity
based on patient symptoms and vital signs.

Author: Smart Village Healthcare Project
Date: 2026
"""

# Import required libraries
import joblib  # For loading saved models
import pandas as pd  # For data manipulation

# ============================================
# LOAD TRAINED MODELS AND ENCODERS
# ============================================

print("Loading trained models...")

# Load the best trained model
try:
    model = joblib.load('best_emergency_model.pkl')
    print("✓ Model loaded successfully")
except FileNotFoundError:
    print("✗ Error: best_emergency_model.pkl not found")
    print("  Please run emergency_severity_model.py first to train the model")
    exit(1)

# Load the label encoders
try:
    label_encoders = joblib.load('label_encoders.pkl')
    print("✓ Label encoders loaded successfully")
except FileNotFoundError:
    print("✗ Error: label_encoders.pkl not found")
    print("  Please run emergency_severity_model.py first to generate encoders")
    exit(1)

# Define the mapping from numerical predictions to text labels
severity_map = {
    0: 'Low Risk',
    1: 'Medium Risk',
    2: 'High Risk'
}

print("Models loaded. Ready for predictions.\n")

# ============================================
# PREDICTION FUNCTION
# ============================================

def predict_emergency_severity(
    Age,
    Pregnancy_Status,
    Body_Temperature,
    Pain_Severity,
    Breathing_Difficulty,
    Heart_Rate,
    Chest_Pain,
    Dizziness,
    Emergency_Type,
    Fever
):
    """
    Predict emergency severity based on patient symptoms and vital signs.
    
    This function accepts patient data as individual parameters and returns
    the predicted emergency severity level (Low Risk, Medium Risk, or High Risk).
    
    Parameters:
    -----------
    Age : int
        Patient's age in years (e.g., 45)
        
    Pregnancy_Status : str
        Whether patient is pregnant ('Yes' or 'No')
        
    Body_Temperature : float
        Body temperature in Celsius (e.g., 38.5)
        
    Pain_Severity : str
        Pain level ('Low', 'Medium', or 'High')
        
    Breathing_Difficulty : str
        Whether patient has breathing difficulty ('Yes' or 'No')
        
    Heart_Rate : int
        Heart rate in beats per minute (e.g., 110)
        
    Chest_Pain : str
        Whether patient has chest pain ('Yes' or 'No')
        
    Dizziness : str
        Whether patient is experiencing dizziness ('Yes' or 'No')
        
    Emergency_Type : str
        Type of emergency ('Cardiac', 'Respiratory', 'Trauma', 'Infection',
                          'Neurological', 'Gastrointestinal', or 'Other')
        
    Fever : str
        Whether patient has fever ('Yes' or 'No')
    
    Returns:
    --------
    str : Predicted emergency severity ('Low Risk', 'Medium Risk', or 'High Risk')
    
    Example:
    --------
    >>> result = predict_emergency_severity(
    ...     Age=45,
    ...     Pregnancy_Status='No',
    ...     Body_Temperature=38.5,
    ...     Pain_Severity='Medium',
    ...     Breathing_Difficulty='Yes',
    ...     Heart_Rate=110,
    ...     Chest_Pain='No',
    ...     Dizziness='Yes',
    ...     Emergency_Type='Respiratory',
    ...     Fever='Yes'
    ... )
    >>> print(result)
    'High Risk'
    """
    
    # Create a dictionary with the input parameters
    # This organizes the data in a structured format
    input_data = {
        'Age': Age,
        'Pregnancy_Status': Pregnancy_Status,
        'Body_Temperature': Body_Temperature,
        'Pain_Severity': Pain_Severity,
        'Breathing_Difficulty': Breathing_Difficulty,
        'Heart_Rate': Heart_Rate,
        'Chest_Pain': Chest_Pain,
        'Dizziness': Dizziness,
        'Emergency_Type': Emergency_Type,
        'Fever': Fever
    }
    
    # Convert the dictionary to a pandas DataFrame
    # DataFrame is a 2D data structure that the model expects
    df = pd.DataFrame([input_data])
    
    # Ensure all required columns are present in the correct order
    required_columns = [
        'Age', 'Pregnancy_Status', 'Body_Temperature', 'Pain_Severity',
        'Breathing_Difficulty', 'Heart_Rate', 'Chest_Pain', 'Dizziness',
        'Emergency_Type', 'Fever'
    ]
    df = df[required_columns]
    
    # Encode categorical variables using the loaded label encoders
    # The model was trained on numerical data, so we need to convert
    # categorical text (e.g., 'Yes'/'No') to numbers (e.g., 1/0)
    for col, encoder in label_encoders.items():
        if col in df.columns:
            try:
                df[col] = encoder.transform(df[col])
            except ValueError as e:
                raise ValueError(
                    f"Unknown value '{df[col].values[0]}' for column '{col}'. "
                    f"Expected one of: {list(encoder.classes_)}"
                )
    
    # Make prediction using the loaded model
    # predict() returns the predicted class as a number (0, 1, or 2)
    prediction = model.predict(df)
    
    # Convert numerical prediction to text label
    predicted_severity = severity_map[prediction[0]]
    
    return predicted_severity


# ============================================
# EXAMPLE USAGE
# ============================================

if __name__ == "__main__":
    """
    Example usage of the prediction function.
    This runs when you execute the script directly.
    """
    
    print("=" * 60)
    print("EMERGENCY SEVERITY PREDICTION EXAMPLE")
    print("=" * 60)
    
    # Example 1: High Risk Patient
    print("\n--- Example 1: High Risk Patient ---")
    patient1 = predict_emergency_severity(
        Age=65,
        Pregnancy_Status='No',
        Body_Temperature=39.5,
        Pain_Severity='High',
        Breathing_Difficulty='Yes',
        Heart_Rate=130,
        Chest_Pain='Yes',
        Dizziness='Yes',
        Emergency_Type='Cardiac',
        Fever='Yes'
    )
    print(f"Predicted Severity: {patient1}")
    
    # Example 2: Medium Risk Patient
    print("\n--- Example 2: Medium Risk Patient ---")
    patient2 = predict_emergency_severity(
        Age=45,
        Pregnancy_Status='No',
        Body_Temperature=38.5,
        Pain_Severity='Medium',
        Breathing_Difficulty='No',
        Heart_Rate=95,
        Chest_Pain='No',
        Dizziness='Yes',
        Emergency_Type='Respiratory',
        Fever='Yes'
    )
    print(f"Predicted Severity: {patient2}")
    
    # Example 3: Low Risk Patient
    print("\n--- Example 3: Low Risk Patient ---")
    patient3 = predict_emergency_severity(
        Age=25,
        Pregnancy_Status='No',
        Body_Temperature=37.0,
        Pain_Severity='Low',
        Breathing_Difficulty='No',
        Heart_Rate=75,
        Chest_Pain='No',
        Dizziness='No',
        Emergency_Type='Other',
        Fever='No'
    )
    print(f"Predicted Severity: {patient3}")
    
    # Example 4: Pregnant Patient (High Risk)
    print("\n--- Example 4: Pregnant Patient ---")
    patient4 = predict_emergency_severity(
        Age=30,
        Pregnancy_Status='Yes',
        Body_Temperature=38.0,
        Pain_Severity='Medium',
        Breathing_Difficulty='No',
        Heart_Rate=90,
        Chest_Pain='No',
        Dizziness='Yes',
        Emergency_Type='Gastrointestinal',
        Fever='Yes'
    )
    print(f"Predicted Severity: {patient4}")
    
    print("\n" + "=" * 60)
    print("Examples completed successfully!")
    print("=" * 60)
