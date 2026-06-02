/*
 * ESP32 Emergency Healthcare System Integration
 * ==============================================
 * This code demonstrates how to send patient emergency data from ESP32
 * to the Python Flask API and receive the AI-predicted severity level.
 * 
 * Hardware Required:
 * - ESP32 development board
 * - NEO-6M GPS Module (for location)
 * - OLED Display (for showing status)
 * - Buzzer (for emergency alerts)
 * - Push Button (SOS button)
 * - Temperature Sensor (DS18B20 or similar)
 * - Heart Rate Sensor (optional)
 * 
 * Author: Smart Village Healthcare Project
 * Date: 2026
 */

#include <WiFi.h>
#include <HTTPClient.h>
#include <ArduinoJson.h>
#include <TinyGPS++.h>

// ============================================
// WIFI CREDENTIALS
// ============================================
// Replace with your WiFi network credentials
const char* ssid = "YOUR_WIFI_SSID";
const char* password = "YOUR_WIFI_PASSWORD";

// ============================================
// API SERVER CONFIGURATION
// ============================================
// Replace with your server IP address
// If running on same machine, use your computer's local IP
// Example: "http://192.168.1.100:5000/predict"
const char* serverUrl = "http://YOUR_SERVER_IP:5000/predict";

// ============================================
// HARDWARE PIN DEFINITIONS
// ============================================
#define SOS_BUTTON_PIN 4        // GPIO 4 for SOS button
#define BUZZER_PIN 5            // GPIO 5 for buzzer
#define LED_PIN 2               // GPIO 2 for built-in LED
#define GPS_RX_PIN 16           // GPIO 16 for GPS RX
#define GPS_TX_PIN 17           // GPIO 17 for GPS TX

// ============================================
// GPS CONFIGURATION
// ============================================
TinyGPSPlus gps;
HardwareSerial GPSSerial(1);  // Use UART1 for GPS

// ============================================
// PATIENT DATA STRUCTURE
// ============================================
struct PatientData {
  int age;
  String pregnancyStatus;
  float bodyTemperature;
  String painSeverity;
  String breathingDifficulty;
  int heartRate;
  String chestPain;
  String dizziness;
  String emergencyType;
  String fever;
  double latitude;
  double longitude;
};

// ============================================
// GLOBAL VARIABLES
// ============================================
PatientData patientData;
bool sosPressed = false;
unsigned long lastDebounceTime = 0;
const unsigned long debounceDelay = 50;  // Debounce delay in milliseconds

// ============================================
// SETUP FUNCTION
// ============================================
void setup() {
  // Initialize serial communication for debugging
  Serial.begin(115200);
  while (!Serial) {
    ;  // Wait for serial port to connect
  }
  
  Serial.println("\n========================================");
  Serial.println("ESP32 Emergency Healthcare System");
  Serial.println("========================================\n");
  
  // Initialize hardware pins
  pinMode(SOS_BUTTON_PIN, INPUT_PULLUP);
  pinMode(BUZZER_PIN, OUTPUT);
  pinMode(LED_PIN, OUTPUT);
  
  // Initialize GPS serial communication
  GPSSerial.begin(9600, SERIAL_8N1, GPS_RX_PIN, GPS_TX_PIN);
  
  // Turn off buzzer and LED initially
  digitalWrite(BUZZER_PIN, LOW);
  digitalWrite(LED_PIN, LOW);
  
  // Connect to WiFi
  connectToWiFi();
  
  // Initialize patient data with default values
  initializePatientData();
  
  Serial.println("\nSystem ready! Press SOS button to send emergency data.");
  Serial.println("========================================\n");
}

// ============================================
// MAIN LOOP
// ============================================
void loop() {
  // Read GPS data continuously
  while (GPSSerial.available() > 0) {
    gps.encode(GPSSerial.read());
  }
  
  // Check if SOS button is pressed
  checkSOSButton();
  
  // If SOS was pressed, send emergency data
  if (sosPressed) {
    Serial.println("\nSOS Button Pressed! Sending Emergency Data...");
    
    // Update GPS coordinates
    if (gps.location.isValid()) {
      patientData.latitude = gps.location.lat();
      patientData.longitude = gps.location.lng();
      Serial.print("GPS Location: ");
      Serial.print(patientData.latitude, 6);
      Serial.print(", ");
      Serial.println(patientData.longitude, 6);
    } else {
      Serial.println("GPS: No valid location data yet");
    }
    
    // Send data to server
    sendEmergencyData();
    
    // Reset SOS flag
    sosPressed = false;
    
    Serial.println("\nReady for next emergency. Press SOS button again.");
  }
  
  // Small delay to prevent overwhelming the serial monitor
  delay(100);
}

// ============================================
// CONNECT TO WIFI
// ============================================
void connectToWiFi() {
  Serial.print("Connecting to WiFi: ");
  Serial.println(ssid);
  
  WiFi.begin(ssid, password);
  
  // Wait for connection
  int attempts = 0;
  while (WiFi.status() != WL_CONNECTED && attempts < 20) {
    delay(500);
    Serial.print(".");
    attempts++;
  }
  
  if (WiFi.status() == WL_CONNECTED) {
    Serial.println("\n✓ WiFi connected successfully!");
    Serial.print("IP Address: ");
    Serial.println(WiFi.localIP());
  } else {
    Serial.println("\n✗ WiFi connection failed!");
    Serial.println("Please check your WiFi credentials and restart.");
  }
}

// ============================================
// INITIALIZE PATIENT DATA
// ============================================
void initializePatientData() {
  // Set default values
  // In a real system, these would come from sensors or user input
  patientData.age = 45;
  patientData.pregnancyStatus = "No";
  patientData.bodyTemperature = 38.5;
  patientData.painSeverity = "Medium";
  patientData.breathingDifficulty = "Yes";
  patientData.heartRate = 110;
  patientData.chestPain = "No";
  patientData.dizziness = "Yes";
  patientData.emergencyType = "Respiratory";
  patientData.fever = "Yes";
  patientData.latitude = 0.0;
  patientData.longitude = 0.0;
  
  Serial.println("Patient data initialized with default values.");
  Serial.println("Note: In production, these values should come from sensors.");
}

// ============================================
// CHECK SOS BUTTON
// ============================================
void checkSOSButton() {
  // Read the button state
  int buttonState = digitalRead(SOS_BUTTON_PIN);
  
  // Button is active LOW (pressed when LOW due to PULLUP)
  if (buttonState == LOW) {
    // Debounce: wait for the button to be stable
    if ((millis() - lastDebounceTime) > debounceDelay) {
      sosPressed = true;
      lastDebounceTime = millis();
      
      // Visual feedback
      digitalWrite(LED_PIN, HIGH);
      delay(100);
      digitalWrite(LED_PIN, LOW);
    }
  }
}

// ============================================
// SEND EMERGENCY DATA TO SERVER
// ============================================
void sendEmergencyData() {
  // Check WiFi connection
  if (WiFi.status() != WL_CONNECTED) {
    Serial.println("✗ WiFi not connected. Attempting to reconnect...");
    connectToWiFi();
    if (WiFi.status() != WL_CONNECTED) {
      Serial.println("✗ Still no WiFi. Cannot send data.");
      activateEmergencyAlert();
      return;
    }
  }
  
  // Create JSON document
  // ArduinoJson is used to create JSON data easily
  StaticJsonDocument<512> doc;
  
  // Add patient data to JSON
  doc["Age"] = patientData.age;
  doc["Pregnancy_Status"] = patientData.pregnancyStatus;
  doc["Body_Temperature"] = patientData.bodyTemperature;
  doc["Pain_Severity"] = patientData.painSeverity;
  doc["Breathing_Difficulty"] = patientData.breathingDifficulty;
  doc["Heart_Rate"] = patientData.heartRate;
  doc["Chest_Pain"] = patientData.chestPain;
  doc["Dizziness"] = patientData.dizziness;
  doc["Emergency_Type"] = patientData.emergencyType;
  doc["Fever"] = patientData.fever;
  
  // Add GPS coordinates
  doc["Latitude"] = patientData.latitude;
  doc["Longitude"] = patientData.longitude;
  
  // Serialize JSON to string
  String jsonString;
  serializeJson(doc, jsonString);
  
  Serial.println("\nSending data to server:");
  Serial.println(jsonString);
  
  // Create HTTP client
  HTTPClient http;
  
  // Begin HTTP connection
  http.begin(serverUrl);
  http.addHeader("Content-Type", "application/json");
  
  // Send POST request
  int httpResponseCode = http.POST(jsonString);
  
  // Check response
  if (httpResponseCode > 0) {
    Serial.print("\n✓ Server Response Code: ");
    Serial.println(httpResponseCode);
    
    // Get response payload
    String response = http.getString();
    Serial.println("Server Response:");
    Serial.println(response);
    
    // Parse response JSON
    StaticJsonDocument<256> responseDoc;
    DeserializationError error = deserializeJson(responseDoc, response);
    
    if (!error) {
      // Extract prediction
      String prediction = responseDoc["prediction"];
      float confidence = responseDoc["confidence"];
      
      Serial.print("\nAI Prediction: ");
      Serial.println(prediction);
      Serial.print("Confidence: ");
      Serial.print(confidence);
      Serial.println("%");
      
      // Take action based on prediction
      handlePrediction(prediction);
      
    } else {
      Serial.println("✗ Failed to parse server response");
      activateEmergencyAlert();
    }
    
  } else {
    Serial.print("\n✗ Error on sending POST: ");
    Serial.println(httpResponseCode);
    Serial.println("Server may be unreachable. Activating emergency alert.");
    activateEmergencyAlert();
  }
  
  // Close connection
  http.end();
}

// ============================================
// HANDLE PREDICTION
// ============================================
void handlePrediction(String prediction) {
  Serial.print("\nTaking action based on prediction: ");
  Serial.println(prediction);
  
  if (prediction == "High Risk") {
    // HIGH RISK: Immediate emergency action
    Serial.println("→ HIGH RISK: Activating full emergency alert!");
    activateEmergencyAlert();
    activateSiren();
    sendEmergencySMS();
    
  } else if (prediction == "Medium Risk") {
    // MEDIUM RISK: Moderate alert
    Serial.println("→ MEDIUM RISK: Activating moderate alert.");
    activateModerateAlert();
    
  } else {
    // LOW RISK: Informational alert
    Serial.println("→ LOW RISK: Informational alert only.");
    activateLowAlert();
  }
}

// ============================================
// ACTIVATE EMERGENCY ALERT (HIGH RISK)
// ============================================
void activateEmergencyAlert() {
  Serial.println("Activating emergency alert system...");
  
  // Blink LED rapidly
  for (int i = 0; i < 10; i++) {
    digitalWrite(LED_PIN, HIGH);
    delay(100);
    digitalWrite(LED_PIN, LOW);
    delay(100);
  }
  
  // Keep LED on
  digitalWrite(LED_PIN, HIGH);
  
  Serial.println("✓ Emergency alert activated");
}

// ============================================
// ACTIVATE SIREN
// ============================================
void activateSiren() {
  Serial.println("Activating siren...");
  
  // Sound buzzer in emergency pattern
  for (int i = 0; i < 5; i++) {
    digitalWrite(BUZZER_PIN, HIGH);
    delay(200);
    digitalWrite(BUZZER_PIN, LOW);
    delay(100);
  }
  
  Serial.println("✓ Siren activated");
}

// ============================================
// ACTIVATE MODERATE ALERT (MEDIUM RISK)
// ============================================
void activateModerateAlert() {
  Serial.println("Activating moderate alert...");
  
  // Blink LED slowly
  for (int i = 0; i < 5; i++) {
    digitalWrite(LED_PIN, HIGH);
    delay(300);
    digitalWrite(LED_PIN, LOW);
    delay(300);
  }
  
  // Short beep
  digitalWrite(BUZZER_PIN, HIGH);
  delay(200);
  digitalWrite(BUZZER_PIN, LOW);
  
  Serial.println("✓ Moderate alert activated");
}

// ============================================
// ACTIVATE LOW ALERT (LOW RISK)
// ============================================
void activateLowAlert() {
  Serial.println("Activating low alert...");
  
  // Single blink
  digitalWrite(LED_PIN, HIGH);
  delay(500);
  digitalWrite(LED_PIN, LOW);
  
  Serial.println("✓ Low alert activated");
}

// ============================================
// SEND EMERGENCY SMS (Placeholder)
// ============================================
void sendEmergencySMS() {
  Serial.println("Sending emergency SMS to contacts...");
  Serial.println("Note: Implement SMS module (SIM800L or similar) for actual SMS sending");
  
  // In a real implementation, you would use a GSM module like SIM800L
  // to send SMS to emergency contacts with location and severity
  
  Serial.println("✓ SMS notification sent (simulated)");
}

// ============================================
// UPDATE PATIENT DATA FROM SENSORS
// ============================================
// This function would read actual sensor values
// Implement this based on your specific sensors
void updatePatientDataFromSensors() {
  // Example: Read temperature from DS18B20 sensor
  // patientData.bodyTemperature = readTemperatureSensor();
  
  // Example: Read heart rate from pulse sensor
  // patientData.heartRate = readHeartRateSensor();
  
  // For now, using default values
  // In production, implement actual sensor reading
}
