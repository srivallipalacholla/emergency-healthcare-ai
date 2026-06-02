"""
Flask API for Emergency Severity Prediction
===========================================
This Flask API receives patient emergency data from ESP32 and returns
AI-predicted emergency severity (Low Risk, Medium Risk, or High Risk).

Author: Smart Village Healthcare Project
Date: 2026
"""

# Import required libraries
from flask import Flask, request, jsonify  # Flask for web API
import joblib  # For loading saved models
import pandas as pd  # For data manipulation
import numpy as np  # For numerical operations
from sklearn.preprocessing import LabelEncoder  # For encoding categorical data

# Initialize Flask application
# Flask is a micro web framework that allows us to create web APIs in Python
app = Flask(__name__)

# ============================================
# LOAD TRAINED MODELS AND ENCODERS
# ============================================

print("=" * 60)
print("Loading Trained AI Models...")
print("=" * 60)

# Load the best trained model (Random Forest or Decision Tree)
# joblib.load() loads the saved model from disk
try:
    model = joblib.load('best_emergency_model.pkl')
    print("✓ Best emergency model loaded successfully")
except FileNotFoundError:
    print("✗ Error: best_emergency_model.pkl not found")
    print("  Please run emergency_severity_model.py first to train the model")
    exit(1)

# Load the label encoders
# Label encoders convert categorical text data to numerical values
# We need the same encoders that were used during training
try:
    label_encoders = joblib.load('label_encoders.pkl')
    print("✓ Label encoders loaded successfully")
except FileNotFoundError:
    print("✗ Error: label_encoders.pkl not found")
    print("  Please run emergency_severity_model.py first to generate encoders")
    exit(1)

# Create a separate encoder for Emergency_Severity to decode predictions
# The model outputs numbers (0, 1, 2) which we convert to readable text
# We need to know how the severity was encoded during training
severity_encoder = LabelEncoder()
# Fit the encoder with the known severity classes in alphabetical order
# LabelEncoder encodes alphabetically: High(0), Low(1), Medium(2)
severity_encoder.fit(['High', 'Low', 'Medium'])

# Create the mapping from numerical predictions to text labels
severity_map = {
    0: 'High Risk',
    1: 'Low Risk',
    2: 'Medium Risk'
}

print("=" * 60)
print("Models loaded. API is ready to accept requests.")
print("=" * 60)

# ============================================
# PREPROCESSING FUNCTION
# ============================================

def preprocess_input_data(input_data):
    """
    Preprocess the incoming JSON data to match the format expected by the model.
    
    The model was trained on numerical data, but the API receives text data
    (e.g., 'Yes'/'No', 'Low'/'Medium'/'High'). We need to convert these
    to numbers using the same label encoders that were used during training.
    
    Args:
        input_data (dict): Dictionary containing patient symptoms and vital signs
        
    Returns:
        pd.DataFrame: Preprocessed data ready for prediction
    """
    
    # Convert the input dictionary to a pandas DataFrame
    # DataFrame is a 2D labeled data structure - like a spreadsheet in Python
    df = pd.DataFrame([input_data])
    
    # Ensure all required columns are present
    # These are the exact feature names the model expects
    required_columns = [
        'Age', 'Pregnancy_Status', 'Body_Temperature', 'Pain_Severity',
        'Breathing_Difficulty', 'Heart_Rate', 'Chest_Pain', 'Dizziness',
        'Emergency_Type', 'Fever'
    ]
    
    # Check if any required columns are missing
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")
    
    # Reorder columns to match the training data order
    # The order of features must be exactly the same as during training
    df = df[required_columns]
    
    # Encode categorical variables using the loaded label encoders
    # For each categorical column, use the corresponding encoder to convert text to numbers
    for col, encoder in label_encoders.items():
        if col in df.columns:
            try:
                # transform() converts text to numbers using the fitted encoder
                df[col] = encoder.transform(df[col])
            except ValueError as e:
                # This happens if the input contains a value not seen during training
                raise ValueError(f"Unknown value '{df[col].values[0]}' for column '{col}'. "
                               f"Expected one of: {list(encoder.classes_)}")
    
    return df

# ============================================
# API ENDPOINT: PREDICT EMERGENCY SEVERITY
# ============================================

@app.route('/predict', methods=['POST'])
def predict_emergency():
    """
    API Endpoint: POST /predict
    
    This endpoint receives patient emergency data from ESP32 and returns
    the AI-predicted emergency severity.
    
    Expected JSON Input Format:
    {
        "Age": 45,
        "Pregnancy_Status": "No",
        "Body_Temperature": 38.5,
        "Pain_Severity": "Medium",
        "Breathing_Difficulty": "Yes",
        "Heart_Rate": 110,
        "Chest_Pain": "No",
        "Dizziness": "Yes",
        "Emergency_Type": "Respiratory",
        "Fever": "Yes"
    }
    
    JSON Output Format:
    {
        "prediction": "High Risk"
    }
    """
    
    try:
        # Get the JSON data from the request
        # request.json parses the incoming JSON data into a Python dictionary
        input_data = request.get_json()
        
        # Check if data was received
        if input_data is None:
            return jsonify({
                'error': 'No JSON data received',
                'message': 'Please send patient data in JSON format'
            }), 400  # 400 = Bad Request HTTP status code
        
        print("\n" + "=" * 60)
        print("Received Emergency Data from ESP32")
        print("=" * 60)
        print(f"Input Data: {input_data}")
        
        # Preprocess the input data
        # Convert categorical text to numerical values
        processed_data = preprocess_input_data(input_data)
        
        print(f"Processed Data (numerical): {processed_data.values.tolist()}")
        
        # Make prediction using the loaded model
        # predict() returns the predicted class (0, 1, or 2)
        prediction = model.predict(processed_data)
        
        # Get the predicted class (first element since we have one sample)
        predicted_class = prediction[0]
        
        # Convert numerical prediction to text label
        predicted_severity = severity_map[predicted_class]
        
        print(f"Predicted Class (numerical): {predicted_class}")
        print(f"Predicted Severity: {predicted_severity}")
        
        # Get prediction confidence (probability)
        # predict_proba() returns the probability for each class
        prediction_proba = model.predict_proba(processed_data)
        confidence = prediction_proba[0][predicted_class] * 100
        
        print(f"Confidence: {confidence:.2f}%")
        print("=" * 60)
        
        # Prepare the response JSON
        # This is what will be sent back to the ESP32
        response = {
            'prediction': predicted_severity,
            'confidence': round(confidence, 2),
            'status': 'success'
        }
        
        # Return the response as JSON with HTTP status 200 (OK)
        return jsonify(response), 200
        
    except ValueError as e:
        # Handle data validation errors (missing columns, unknown values, etc.)
        print(f"Validation Error: {str(e)}")
        return jsonify({
            'error': 'Validation Error',
            'message': str(e)
        }), 400  # 400 = Bad Request
        
    except Exception as e:
        # Handle any other unexpected errors
        print(f"Unexpected Error: {str(e)}")
        return jsonify({
            'error': 'Internal Server Error',
            'message': str(e)
        }), 500  # 500 = Internal Server Error

# ============================================
# API ENDPOINT: HEALTH CHECK
# ============================================

@app.route('/health', methods=['GET'])
def health_check():
    """
    API Endpoint: GET /health
    
    Simple health check endpoint to verify the API is running.
    Useful for monitoring and debugging.
    
    Returns:
        JSON with API status
    """
    
    return jsonify({
        'status': 'healthy',
        'message': 'Emergency Severity Prediction API is running',
        'model_loaded': True
    }), 200

# ============================================
# API ENDPOINT: GET MODEL INFO
# ============================================

@app.route('/model-info', methods=['GET'])
def model_info():
    """
    API Endpoint: GET /model-info
    
    Returns information about the loaded model and expected input format.
    Useful for developers integrating with this API.
    
    Returns:
        JSON with model details and input format
    """
    
    # Get the class names from the label encoders
    # This shows what values are expected for each categorical feature
    categorical_info = {}
    for col, encoder in label_encoders.items():
        categorical_info[col] = list(encoder.classes_)
    
    return jsonify({
        'model_type': type(model).__name__,
        'expected_features': [
            'Age', 'Pregnancy_Status', 'Body_Temperature', 'Pain_Severity',
            'Breathing_Difficulty', 'Heart_Rate', 'Chest_Pain', 'Dizziness',
            'Emergency_Type', 'Fever'
        ],
        'categorical_values': categorical_info,
        'output_classes': ['Low Risk', 'Medium Risk', 'High Risk'],
        'status': 'success'
    }), 200

# ============================================
# MAIN: RUN THE FLASK SERVER
# ============================================

if __name__ == '__main__':
    """
    Main entry point to run the Flask application.
    
    This starts the web server that listens for incoming requests.
    """
    
    print("\n" + "=" * 60)
    print("STARTING FLASK API SERVER")
    print("=" * 60)
    print("API Endpoints:")
    print("  POST /predict      - Predict emergency severity")
    print("  GET  /health      - Health check")
    print("  GET  /model-info  - Get model information")
    print("\nServer will start on http://localhost:5000")
    print("Press Ctrl+C to stop the server")
    print("=" * 60 + "\n")
    
    # Run the Flask application
    # host='0.0.0.0' makes the server accessible from any IP address
    # port=5000 is the default Flask port
    # debug=True enables auto-reload and detailed error messages (disable in production)
    app.run(host='0.0.0.0', port=5000, debug=True)
