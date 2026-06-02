"""
Test Script for Flask API
==========================
This script tests the Flask API endpoints to verify they work correctly.
"""

import urllib.request
import urllib.parse
import json

# API endpoint URL
api_url = "http://localhost:5000/predict"

# Test data - High Risk patient
test_data = {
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

print("=" * 60)
print("TESTING FLASK API")
print("=" * 60)
print(f"\nSending POST request to: {api_url}")
print(f"Test Data: {json.dumps(test_data, indent=2)}")

try:
    # Convert data to JSON and encode
    json_data = json.dumps(test_data).encode('utf-8')
    
    # Create request
    req = urllib.request.Request(
        api_url,
        data=json_data,
        headers={'Content-Type': 'application/json'},
        method='POST'
    )
    
    # Send POST request
    with urllib.request.urlopen(req) as response:
        response_data = response.read().decode('utf-8')
        response_json = json.loads(response_data)
        
        print(f"\nResponse Status Code: {response.status}")
        print(f"Response Body: {json.dumps(response_json, indent=2)}")
        
        if response.status == 200:
            print("\n✓ API Test Successful!")
        else:
            print(f"\n✗ API Test Failed with status code {response.status}")
        
except Exception as e:
    print(f"\n✗ Error: {str(e)}")
    print("Make sure the Flask API server is running on http://localhost:5000")

print("=" * 60)
