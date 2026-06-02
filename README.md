# AI-Powered Smart Village Healthcare and Emergency Assistance System

## Emergency Severity Prediction Model

This project uses Machine Learning to predict emergency severity (Low/Medium/High Risk) based on patient symptoms and vital signs. It's designed for IoT integration with ESP32-based healthcare devices.

---

## Project Overview

**Goal**: Predict whether a patient condition is Low Risk, Medium Risk, or High Risk based on symptoms and vital signs.

**Input Features**:
- Age
- Pregnancy Status (Yes/No)
- Body Temperature
- Pain Severity (Low/Medium/High)
- Breathing Difficulty (Yes/No)
- Heart Rate
- Chest Pain (Yes/No)
- Dizziness (Yes/No)
- Emergency Type
- Fever (Yes/No)

**Output**: Emergency Severity (Low/Medium/High Risk)

---

## Features Explained

| Feature | Type | Why It's Used |
|---------|------|---------------|
| **Age** | Numerical | Older patients are at higher risk for severe conditions |
| **Pregnancy Status** | Categorical | Pregnant women need special care and are at higher risk |
| **Body Temperature** | Numerical | High fever (>38°C) indicates infection or serious condition |
| **Pain Severity** | Categorical | Severe pain often indicates serious conditions |
| **Breathing Difficulty** | Categorical | Breathing problems are life-threatening (high risk) |
| **Heart Rate** | Numerical | Abnormal heart rate indicates cardiac issues |
| **Chest Pain** | Categorical | Can indicate heart attack (very high risk) |
| **Dizziness** | Categorical | Can indicate stroke or other serious conditions |
| **Emergency Type** | Categorical | Different types have different risk levels |
| **Fever** | Categorical | Indicates infection or inflammation |

---

## Installation

### Prerequisites
- Python 3.8 or higher
- pip (Python package manager)

### Step 1: Install Required Libraries

```bash
pip install -r requirements.txt
```

Or install individually:
```bash
pip install pandas numpy scikit-learn joblib matplotlib seaborn flask
```

---

## Usage

### Step 1: Train the AI Model

Run the main script to generate synthetic data, train models, and save them:

```bash
python emergency_severity_model.py
```

**What this does**:
1. Generates 1000 synthetic patient records
2. Preprocesses categorical data (converts text to numbers)
3. Splits data into training (80%) and testing (20%) sets
4. Trains Decision Tree model
5. Trains Random Forest model
6. Compares accuracy of both models
7. Displays confusion matrix and accuracy
8. Saves the best model to disk
9. Makes an example prediction

**Output Files Generated**:
- `emergency_data.csv` - Synthetic dataset
- `best_emergency_model.pkl` - Best trained model
- `decision_tree_model.pkl` - Decision Tree model
- `random_forest_model.pkl` - Random Forest model
- `label_encoders.pkl` - Encoders for preprocessing new data
- `confusion_matrix_decision_tree.png` - Decision Tree evaluation plot
- `confusion_matrix_random_forest.png` - Random Forest evaluation plot

---

### Step 2: Use the Trained Model for Predictions

After training, you can load the model and make predictions on new patient data:

```python
import joblib
import pandas as pd

# Load the trained model
model = joblib.load('best_emergency_model.pkl')
label_encoders = joblib.load('label_encoders.pkl')

# New patient data
new_patient = {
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

# Convert to DataFrame
df = pd.DataFrame([new_patient])

# Encode categorical variables
for col, le in label_encoders.items():
    if col in df.columns:
        df[col] = le.transform(df[col])

# Make prediction
prediction = model.predict(df)

# Decode result
severity_map = {0: 'Low Risk', 1: 'Medium Risk', 2: 'High Risk'}
predicted_severity = severity_map[prediction[0]]

print(f"Predicted Severity: {predicted_severity}")
```

---

## Model Performance

After training, you'll see output like this:

```
MODEL COMPARISON
============================================================
Decision Tree Accuracy: 94.50%
Random Forest Accuracy: 96.80%

✓ Random Forest performs better by 2.30%
```

**Random Forest** typically performs better because:
- It uses multiple decision trees (ensemble method)
- Reduces overfitting
- More robust to noise in data

---

## IoT Integration

### How ESP32 Sends Data to AI Model

1. **ESP32 collects sensor data** (temperature, heart rate, GPS)
2. **User enters symptoms** via mobile app (pain, dizziness, etc.)
3. **ESP32 sends HTTP POST request** to Python Flask API server
4. **Server preprocesses data** and loads the trained model
5. **AI model makes prediction**
6. **Server sends JSON response** with severity and recommendation
7. **ESP32 takes action** based on severity (siren, SMS, ambulance call)

### Detailed Integration Guide

See `iot_integration_guide.md` for complete details including:
- ESP32 code examples
- Flask API server code
- Network setup options
- Hardware requirements
- Security considerations
- Troubleshooting tips

---

## Project Structure

```
emergency_severity_prediction/
├── emergency_severity_model.py    # Main training script
├── iot_integration_guide.md       # IoT integration documentation
├── requirements.txt               # Python dependencies
├── README.md                      # This file
├── emergency_data.csv            # Generated synthetic dataset
├── best_emergency_model.pkl      # Saved trained model
├── decision_tree_model.pkl       # Decision Tree model
├── random_forest_model.pkl       # Random Forest model
├── label_encoders.pkl            # Preprocessing encoders
└── confusion_matrix_*.png        # Evaluation plots
```

---

## Understanding the Code (For Beginners)

### What is Machine Learning?

Machine Learning is teaching computers to learn from data without being explicitly programmed. Instead of writing rules like "if temperature > 38, then high risk", we show the computer many examples and let it learn the patterns itself.

### How Our Model Works

1. **Data Generation**: We create 1000 fake patient records with realistic patterns
2. **Data Preprocessing**: Convert text (Yes/No, Low/Medium/High) to numbers (0, 1, 2)
3. **Training**: Show the model 800 examples (training set) and let it learn patterns
4. **Testing**: Test the model on 200 unseen examples (test set) to measure accuracy
5. **Prediction**: Use the trained model to predict severity for new patients

### Decision Tree vs Random Forest

**Decision Tree**: Like a flowchart that asks yes/no questions
```
Is chest pain? → Yes → High Risk
              → No → Is breathing difficulty? → Yes → High Risk
                                            → No → Low Risk
```

**Random Forest**: Creates 100 decision trees and combines their results. More accurate because it's like asking 100 doctors instead of 1.

---

## Example Workflow

### Scenario: Patient presses SOS button

1. **ESP32 reads sensors**:
   - Temperature: 38.5°C
   - Heart Rate: 110 bpm
   - GPS: 12.9716, 77.5946

2. **User enters symptoms via app**:
   - Age: 45
   - Pain Severity: Medium
   - Breathing Difficulty: Yes
   - Dizziness: Yes
   - Emergency Type: Respiratory

3. **ESP32 sends data to server**:
```json
{
  "age": 45,
  "body_temperature": 38.5,
  "heart_rate": 110,
  "pain_severity": "Medium",
  "breathing_difficulty": "Yes",
  ...
}
```

4. **AI model predicts**: High Risk (92.5% confidence)

5. **Server responds**:
```json
{
  "predicted_severity": "High Risk",
  "confidence": 92.5,
  "recommendation": "EMERGENCY! Call ambulance immediately."
}
```

6. **ESP32 takes action**:
   - Activates siren
   - Sends SMS to emergency contacts
   - Calls ambulance service
   - Blinks red LED

---

## Customization

### Change Dataset Size

Edit `emergency_severity_model.py`:
```python
data = generate_synthetic_data(num_samples=2000)  # Increase to 2000
```

### Add New Features

1. Add feature to `generate_synthetic_data()` function
2. Add feature to preprocessing section
3. Retrain the model

### Adjust Model Parameters

In `train_decision_tree()` and `train_random_forest()`:
```python
DecisionTreeClassifier(
    max_depth=15,        # Increase for more complex patterns
    min_samples_split=3  # Decrease for more specific rules
)
```

---

## Troubleshooting

### Issue: ModuleNotFoundError

**Solution**: Install required packages
```bash
pip install -r requirements.txt
```

### Issue: Low accuracy (<80%)

**Solution**: 
- Increase dataset size (more training data)
- Adjust model parameters
- Check if synthetic data patterns are realistic

### Issue: Model file not found

**Solution**: Run the training script first to generate model files
```bash
python emergency_severity_model.py
```

---

## Future Enhancements

- [ ] Add real patient data for training
- [ ] Implement deep learning models
- [ ] Add more vital signs (blood pressure, SpO2)
- [ ] Create mobile app for symptom input
- [ ] Integrate with hospital systems
- [ ] Add voice input for symptoms
- [ ] Implement multi-language support

---

## License

This project is for educational purposes as part of the Smart Village Healthcare initiative.

---

## Contact

For questions about this project, please refer to the IoT integration guide or contact your project instructor.

---

**Good luck with your Smart Village Healthcare project! 🏥🤖**
