# IoT Integration Guide
## ESP32 to AI Model Communication

This guide explains how to integrate the Emergency Severity Prediction AI model with your ESP32-based IoT system.

---

## System Architecture Overview

```
┌─────────────┐         ┌──────────────┐         ┌─────────────┐
│   ESP32     │  HTTP   │   Python     │  Load   │   AI Model  │
│ (IoT Device) │ ──────► │  Flask API   │ ──────► │  (.pkl)     │
└─────────────┘         └──────────────┘         └─────────────┘
      │                         │
      │                         │
      ▼                         ▼
┌─────────────┐         ┌──────────────┐
│   Sensors   │         │   Response   │
│   (GPS,     │         │   (Severity) │
│   Temp,     │         │              │
│   Pulse)    │         └──────────────┘
└─────────────┘
```

---

## How ESP32 Sends Data to AI Model

### Step 1: Collect Sensor Data

The ESP32 collects the following data from sensors:

```cpp
// Example ESP32 Code Structure
struct PatientData {
  int age;                    // User input via mobile app
  bool isPregnant;            // User input via mobile app
  float bodyTemperature;      // From temperature sensor (DS18B20)
  String painSeverity;        // User input: "Low", "Medium", "High"
  bool breathingDifficulty;   // User input via mobile app
  int heartRate;              // From pulse sensor (MAX30102)
  bool chestPain;             // User input via mobile app
  bool dizziness;             // User input via mobile app
  String emergencyType;       // User input via mobile app
  bool fever;                 // Calculated from temperature
  float gpsLatitude;          // From GPS module (NEO-6M)
  float gpsLongitude;         // From GPS module (NEO-6M)
};
```

### Step 2: Send Data via HTTP POST

The ESP32 sends the collected data to a Python Flask API server using HTTP POST request.

```cpp
// ESP32 HTTP POST Example
#include <WiFi.h>
#include <HTTPClient.h>

const char* serverUrl = "http://your-server-ip:5000/predict";

void sendToAIModel(PatientData data) {
  if(WiFi.status() == WL_CONNECTED) {
    HTTPClient http;
    http.begin(serverUrl);
    http.addHeader("Content-Type", "application/json");
    
    // Create JSON payload
    String jsonPayload = "{";
    jsonPayload += "\"age\":" + String(data.age) + ",";
    jsonPayload += "\"pregnancy_status\":\"" + String(data.isPregnant ? "Yes" : "No") + "\",";
    jsonPayload += "\"body_temperature\":" + String(data.bodyTemperature) + ",";
    jsonPayload += "\"pain_severity\":\"" + data.painSeverity + "\",";
    jsonPayload += "\"breathing_difficulty\":\"" + String(data.breathingDifficulty ? "Yes" : "No") + "\",";
    jsonPayload += "\"heart_rate\":" + String(data.heartRate) + ",";
    jsonPayload += "\"chest_pain\":\"" + String(data.chestPain ? "Yes" : "No") + "\",";
    jsonPayload += "\"dizziness\":\"" + String(data.dizziness ? "Yes" : "No") + "\",";
    jsonPayload += "\"emergency_type\":\"" + data.emergencyType + "\",";
    jsonPayload += "\"fever\":\"" + String(data.fever ? "Yes" : "No") + "\",";
    jsonPayload += "\"gps_latitude\":" + String(data.gpsLatitude) + ",";
    jsonPayload += "\"gps_longitude\":" + String(data.gpsLongitude);
    jsonPayload += "}";
    
    // Send POST request
    int httpResponseCode = http.POST(jsonPayload);
    
    if(httpResponseCode > 0) {
      String response = http.getString();
      Serial.println("Server Response: " + response);
      // Process the response (severity level)
    }
    
    http.end();
  }
}
```

---

## Python Flask API Server

Create a Flask API to receive data from ESP32 and return predictions.

### Flask API Code

```python
from flask import Flask, request, jsonify
import joblib
import pandas as pd
from sklearn.preprocessing import LabelEncoder

app = Flask(__name__)

# Load the trained model and encoders
model = joblib.load('best_emergency_model.pkl')
label_encoders = joblib.load('label_encoders.pkl')

# Severity mapping
severity_map = {0: 'Low Risk', 1: 'Medium Risk', 2: 'High Risk'}

@app.route('/predict', methods=['POST'])
def predict():
    """
    Receive patient data from ESP32 and return emergency severity prediction.
    """
    try:
        # Get JSON data from ESP32
        data = request.get_json()
        
        # Extract features (excluding GPS for prediction)
        patient_data = {
            'Age': data['age'],
            'Pregnancy_Status': data['pregnancy_status'],
            'Body_Temperature': data['body_temperature'],
            'Pain_Severity': data['pain_severity'],
            'Breathing_Difficulty': data['breathing_difficulty'],
            'Heart_Rate': data['heart_rate'],
            'Chest_Pain': data['chest_pain'],
            'Dizziness': data['dizziness'],
            'Emergency_Type': data['emergency_type'],
            'Fever': data['fever']
        }
        
        # Convert to DataFrame
        df = pd.DataFrame([patient_data])
        
        # Encode categorical variables
        for col, le in label_encoders.items():
            if col in df.columns:
                # Handle unseen labels
                if df[col].iloc[0] in le.classes_:
                    df[col] = le.transform(df[col])
                else:
                    # Use most common class if unseen
                    df[col] = le.transform([le.classes_[0]])
        
        # Make prediction
        prediction = model.predict(df)
        predicted_severity = severity_map[prediction[0]]
        
        # Get prediction confidence (probability)
        prediction_proba = model.predict_proba(df)
        confidence = float(max(prediction_proba[0])) * 100
        
        # Prepare response
        response = {
            'status': 'success',
            'predicted_severity': predicted_severity,
            'confidence': confidence,
            'gps_latitude': data.get('gps_latitude'),
            'gps_longitude': data.get('gps_longitude'),
            'recommendation': get_recommendation(predicted_severity)
        }
        
        return jsonify(response)
        
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500

def get_recommendation(severity):
    """
    Provide healthcare recommendation based on severity.
    """
    recommendations = {
        'Low Risk': 'Monitor patient at home. Call doctor if symptoms worsen.',
        'Medium Risk': 'Visit nearest healthcare center within 2 hours.',
        'High Risk': 'EMERGENCY! Call ambulance immediately. Alert all nearby hospitals.'
    }
    return recommendations.get(severity, 'Consult a healthcare professional.')

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
```

---

## How Prediction Result Returns to IoT System

### Step 1: Server Processes Request

1. Flask API receives JSON data from ESP32
2. Data is preprocessed (categorical variables encoded)
3. AI model makes prediction
4. Server generates recommendation based on severity
5. Response is prepared as JSON

### Step 2: ESP32 Receives Response

```cpp
// ESP32 processes the response
void processServerResponse(String response) {
  // Parse JSON response
  // Example response:
  // {
  //   "status": "success",
  //   "predicted_severity": "High Risk",
  //   "confidence": 95.5,
  //   "gps_latitude": 12.9716,
  //   "gps_longitude": 77.5946,
  //   "recommendation": "EMERGENCY! Call ambulance immediately."
  // }
  
  // Extract severity
  String severity = extractJsonValue(response, "predicted_severity");
  float confidence = extractJsonFloat(response, "confidence");
  String recommendation = extractJsonValue(response, "recommendation");
  
  // Display on LCD/OLED
  displayOnLCD("Severity: " + severity);
  displayOnLCD("Confidence: " + String(confidence) + "%");
  
  // Take action based on severity
  if(severity == "High Risk") {
    activateSiren();           // Sound emergency siren
    sendSMSToEmergencyContacts();  // Send SMS alert
    triggerAmbulanceCall();    // Call ambulance service
    blinkRedLED();             // Visual alert
  }
  else if(severity == "Medium Risk") {
    sendSMSToFamily();         // Inform family members
    blinkYellowLED();          // Visual warning
  }
  else {
    blinkGreenLED();           // Normal indication
  }
}
```

---

## Complete Data Flow

```
1. USER presses SOS button on ESP32 device
   ↓
2. ESP32 collects sensor data (temperature, heart rate, GPS)
   ↓
3. User enters symptoms via mobile app (pain, dizziness, etc.)
   ↓
4. Mobile app sends symptoms to ESP32 via Bluetooth
   ↓
5. ESP32 combines sensor data + symptoms
   ↓
6. ESP32 sends HTTP POST request to Flask API server
   ↓
7. Flask API receives data and preprocesses it
   ↓
8. AI model (Random Forest) makes prediction
   ↓
9. Server sends JSON response with:
   - Predicted severity (Low/Medium/High)
   - Confidence percentage
   - Healthcare recommendation
   ↓
10. ESP32 receives response
    ↓
11. ESP32 takes action based on severity:
    - High Risk: Siren, SMS to emergency contacts, ambulance call
    - Medium Risk: SMS to family, warning LED
    - Low Risk: Green LED, home monitoring advice
```

---

## Network Setup Options

### Option 1: Local Network (Recommended for Testing)

```
ESP32 ──WiFi──► Your Laptop/PC (running Flask API)
```

- Connect ESP32 to same WiFi as your computer
- Use computer's local IP address (e.g., 192.168.1.100)
- No internet required

### Option 2: Cloud Server (For Production)

```
ESP32 ──WiFi──► Internet ──► Cloud Server (AWS/GCP/Azure)
```

- Deploy Flask API to cloud platform
- Use public IP or domain name
- Requires internet connection

### Option 3: Local Server with Port Forwarding

```
ESP32 ──WiFi──► Router ──► Your PC (Flask API)
```

- Set up port forwarding on router
- Access from anywhere via public IP
- Good for remote monitoring

---

## Required Hardware Components

1. **ESP32 Development Board** - Main microcontroller
2. **DS18B20 Temperature Sensor** - Body temperature
3. **MAX30102 Pulse Sensor** - Heart rate and SpO2
4. **NEO-6M GPS Module** - Location tracking
5. **OLED Display (0.96")** - Display results
6. **Push Button** - SOS trigger
7. **LEDs (Red, Yellow, Green)** - Visual indicators
8. **Buzzer/Siren** - Audio alert
9. **SIM800L GSM Module** - SMS/call capability
10. **Battery (Li-ion)** - Portable power

---

## Required Software Components

1. **Arduino IDE** - ESP32 programming
2. **Python 3.8+** - AI model and Flask API
3. **Flask Library** - Web API framework
4. **scikit-learn** - Machine learning library
5. **pandas, numpy** - Data processing

---

## Security Considerations

1. **Data Encryption**: Use HTTPS instead of HTTP for production
2. **Authentication**: Add API key or token to prevent unauthorized access
3. **Data Privacy**: Don't store personal health data unnecessarily
4. **GPS Privacy**: Allow users to opt-out of location sharing

---

## Troubleshooting Common Issues

### Issue: ESP32 cannot connect to server

**Solution**: 
- Check WiFi connection
- Verify server IP address
- Ensure both devices on same network
- Check firewall settings

### Issue: Prediction always returns same result

**Solution**:
- Verify data preprocessing matches training
- Check label encoder classes
- Ensure categorical values match training data
- Validate sensor readings are accurate

### Issue: Server response is slow

**Solution**:
- Optimize model (reduce tree depth)
- Use faster hardware for server
- Implement caching for repeated requests
- Use async processing

---

## Next Steps for Your Project

1. **Train the AI model** by running `python emergency_severity_model.py`
2. **Set up Flask API** using the provided code
3. **Program ESP32** with sensor integration and HTTP client
4. **Test end-to-end** with simulated emergency scenarios
5. **Deploy to cloud** (optional) for real-world use
6. **Add mobile app** for easier symptom input
7. **Integrate ambulance dispatch** system for high-risk cases

---

## Example Complete Request/Response

### Request from ESP32:
```json
{
  "age": 45,
  "pregnancy_status": "No",
  "body_temperature": 38.5,
  "pain_severity": "Medium",
  "breathing_difficulty": "Yes",
  "heart_rate": 110,
  "chest_pain": "No",
  "dizziness": "Yes",
  "emergency_type": "Respiratory",
  "fever": "Yes",
  "gps_latitude": 12.9716,
  "gps_longitude": 77.5946
}
```

### Response from Server:
```json
{
  "status": "success",
  "predicted_severity": "High Risk",
  "confidence": 92.5,
  "gps_latitude": 12.9716,
  "gps_longitude": 77.5946,
  "recommendation": "EMERGENCY! Call ambulance immediately. Alert all nearby hospitals."
}
```

---

This integration guide provides everything needed to connect your ESP32 IoT device with the AI model for real-time emergency severity prediction.
