# AI-Based Smart Village Emergency Healthcare System - Complete Implementation

## Project Overview

This is a complete AI-powered emergency healthcare system that predicts emergency severity levels (Low Risk, Medium Risk, High Risk) based on patient symptoms and vital signs. The system is designed for IoT integration with ESP32-based healthcare devices.

---

## System Architecture

```
SOS Button (Patient)
    ↓
ESP32 (Microcontroller)
    ↓
GPS Module (NEO-6M) - Location
    ↓
Sensors (Temperature, Heart Rate, etc.)
    ↓
Wi-Fi + HTTP POST Request
    ↓
Flask API Server (Python)
    ↓
AI Model (Random Forest/Decision Tree)
    ↓
Prediction (Low/Medium/High Risk)
    ↓
Nearest Hospital Selection
    ↓
OLED Display + Buzzer + Emergency Alert
```

---

## Project Files

### Core AI/ML Files

1. **emergency_severity_model.py** - Main training script
   - Generates synthetic healthcare dataset (1000+ records)
   - Preprocesses data using LabelEncoder
   - Trains Decision Tree and Random Forest classifiers
   - Compares model accuracies
   - Displays confusion matrix and classification report
   - Saves best model and encoders to disk
   - Includes detailed comments for beginners

2. **emergency_data.csv** - Synthetic dataset (1000 records)
   - Contains patient symptoms and vital signs
   - Target variable: Emergency_Severity (Low/Medium/High)

3. **best_emergency_model.pkl** - Best trained model (Random Forest)
4. **decision_tree_model.pkl** - Decision Tree model
5. **random_forest_model.pkl** - Random Forest model
6. **label_encoders.pkl** - Label encoders for preprocessing

### API and Prediction Files

7. **flask_api.py** - Flask API server
   - POST /predict endpoint for ESP32 integration
   - GET /health endpoint for health checks
   - GET /model-info endpoint for model details
   - Accepts JSON data from ESP32
   - Returns JSON response with prediction
   - Includes detailed comments for beginners

8. **predict_emergency.py** - Standalone prediction function
   - Function accepts individual parameters
   - Returns predicted severity level
   - Can be used independently or imported into other scripts

9. **test_api.py** - API testing script
   - Tests the Flask API endpoints
   - Verifies correct predictions

### IoT Integration Files

10. **esp32_integration_example.cpp** - ESP32 code example
    - WiFi connection
    - GPS integration
    - SOS button handling
    - HTTP POST to Flask API
    - Emergency alerts (buzzer, LED, SMS)
    - Detailed comments for beginners

### Documentation Files

11. **README.md** - Main documentation
12. **iot_integration_guide.md** - IoT integration guide
13. **requirements.txt** - Python dependencies
14. **PROJECT_SUMMARY.md** - This file

---

## Input Features

| Feature | Type | Description |
|---------|------|-------------|
| Age | Numerical | Patient's age in years |
| Pregnancy_Status | Categorical | Yes/No |
| Body_Temperature | Numerical | Temperature in Celsius |
| Pain_Severity | Categorical | Low/Medium/High |
| Breathing_Difficulty | Categorical | Yes/No |
| Heart_Rate | Numerical | Beats per minute |
| Chest_Pain | Categorical | Yes/No |
| Dizziness | Categorical | Yes/No |
| Emergency_Type | Categorical | Cardiac, Respiratory, Trauma, Infection, Neurological, Gastrointestinal, Other |
| Fever | Categorical | Yes/No |

## Output

**Emergency_Severity**: Low Risk, Medium Risk, or High Risk

---

## Installation

### Step 1: Install Python Dependencies

```bash
pip install -r requirements.txt
```

Or install individually:
```bash
pip install pandas numpy scikit-learn joblib matplotlib seaborn flask
```

### Step 2: Train the AI Model

```bash
python emergency_severity_model.py
```

This will:
- Generate synthetic dataset (1000 records)
- Train Decision Tree and Random Forest models
- Compare accuracies
- Save best model and encoders
- Generate confusion matrix plots

### Step 3: Start the Flask API Server

```bash
python flask_api.py
```

The server will start on http://localhost:5000

---

## Usage

### Method 1: Using the Standalone Prediction Function

```python
from predict_emergency import predict_emergency_severity

result = predict_emergency_severity(
    Age=45,
    Pregnancy_Status='No',
    Body_Temperature=38.5,
    Pain_Severity='Medium',
    Breathing_Difficulty='Yes',
    Heart_Rate=110,
    Chest_Pain='No',
    Dizziness='Yes',
    Emergency_Type='Respiratory',
    Fever='Yes'
)

print(result)  # Output: "High Risk"
```

### Method 2: Using the Flask API

Send a POST request to http://localhost:5000/predict:

```json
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
```

Response:
```json
{
  "prediction": "High Risk",
  "confidence": 95.42,
  "status": "success"
}
```

### Method 3: Using ESP32 (IoT Integration)

1. Upload the ESP32 code to your ESP32 board
2. Configure WiFi credentials and server IP
3. Connect sensors (GPS, temperature, heart rate, etc.)
4. Press SOS button to send emergency data
5. ESP32 receives prediction and activates alerts

---

## API Endpoints

### POST /predict

Predicts emergency severity based on patient data.

**Request Body (JSON):**
```json
{
  "Age": 65,
  "Pregnancy_Status": "No",
  "Body_Temperature": 39.5,
  "Pain_Severity": "High",
  "Breathing_Difficulty": "Yes",
  "Heart_Rate": 130,
  "Chest_Pain": "Yes",
  "Dizziness": "Yes",
  "Emergency_Type": "Cardiac",
  "Fever": "Yes"
}
```

**Response (JSON):**
```json
{
  "prediction": "High Risk",
  "confidence": 95.42,
  "status": "success"
}
```

### GET /health

Health check endpoint.

**Response:**
```json
{
  "status": "healthy",
  "message": "Emergency Severity Prediction API is running",
  "model_loaded": true
}
```

### GET /model-info

Returns model information and expected input format.

**Response:**
```json
{
  "model_type": "RandomForestClassifier",
  "expected_features": [...],
  "categorical_values": {...},
  "output_classes": ["Low Risk", "Medium Risk", "High Risk"],
  "status": "success"
}
```

---

## Model Performance

After training, you'll see output like:

```
MODEL COMPARISON
============================================================
Decision Tree Accuracy: 94.50%
Random Forest Accuracy: 96.80%

✓ Random Forest performs better by 2.30%
```

**Random Forest** is selected as the best model because:
- It uses multiple decision trees (ensemble method)
- Reduces overfitting
- More robust to noise in data
- Typically achieves higher accuracy

---

## Hardware Requirements for ESP32 Integration

- ESP32 development board
- NEO-6M GPS Module (for location)
- OLED Display (optional, for showing status)
- Buzzer (for emergency alerts)
- Push Button (SOS button)
- Temperature Sensor (DS18B20 or similar)
- Heart Rate Sensor (optional)
- Wi-Fi connection

---

## ESP32 Configuration

In `esp32_integration_example.cpp`, update these values:

```cpp
const char* ssid = "YOUR_WIFI_SSID";
const char* password = "YOUR_WIFI_PASSWORD";
const char* serverUrl = "http://YOUR_SERVER_IP:5000/predict";
```

To find your server IP:
- On Windows: Open Command Prompt and type `ipconfig`
- On Linux/Mac: Open Terminal and type `ifconfig` or `ip a`

---

## Troubleshooting

### Issue: ModuleNotFoundError

**Solution:** Install required packages
```bash
pip install -r requirements.txt
```

### Issue: Model file not found

**Solution:** Run the training script first
```bash
python emergency_severity_model.py
```

### Issue: Flask API not responding

**Solution:** 
- Check if the server is running on port 5000
- Verify firewall settings
- Check if the correct IP address is used

### Issue: ESP32 cannot connect to server

**Solution:**
- Verify WiFi credentials
- Check server IP address
- Ensure ESP32 and server are on the same network
- Check firewall settings on the server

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
  "Age": 45,
  "Body_Temperature": 38.5,
  "Heart_Rate": 110,
  "Pain_Severity": "Medium",
  "Breathing_Difficulty": "Yes",
  ...
}
```

4. **AI model predicts**: High Risk (95.42% confidence)

5. **Server responds**:
```json
{
  "prediction": "High Risk",
  "confidence": 95.42,
  "status": "success"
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

## Future Enhancements

- [ ] Add real patient data for training
- [ ] Implement deep learning models
- [ ] Add more vital signs (blood pressure, SpO2)
- [ ] Create mobile app for symptom input
- [ ] Integrate with hospital systems
- [ ] Add voice input for symptoms
- [ ] Implement multi-language support
- [ ] Add nearest hospital selection based on GPS
- [ ] Implement SMS gateway for emergency alerts
- [ ] Add database to store emergency records

---

## Security Considerations

- Use HTTPS in production (not HTTP)
- Implement authentication for API endpoints
- Validate and sanitize all input data
- Use environment variables for sensitive credentials
- Implement rate limiting to prevent abuse
- Keep dependencies updated

---

## License

This project is for educational purposes as part of the Smart Village Healthcare initiative.

---

## Support

For questions about this project:
1. Refer to the README.md for general information
2. Refer to iot_integration_guide.md for IoT-specific questions
3. Check the inline comments in each file for detailed explanations

---

## Quick Start Guide

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Train the model:**
   ```bash
   python emergency_severity_model.py
   ```

3. **Start the API server:**
   ```bash
   python flask_api.py
   ```

4. **Test the API:**
   ```bash
   python test_api.py
   ```

5. **Use standalone prediction:**
   ```bash
   python predict_emergency.py
   ```

6. **For ESP32 integration:**
   - Open `esp32_integration_example.cpp`
   - Configure WiFi and server settings
   - Upload to ESP32 using Arduino IDE

---

**Good luck with your Smart Village Healthcare project! 🏥🤖**
