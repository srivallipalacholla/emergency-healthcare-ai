import pickle
import pandas as pd

# Load trained modelmodel
model = pickle.load(open("random_forest_model.pkl","rb"))

print("="*50)
print("SMART VILLAGE HEALTHCARE AI")
print("="*50)

sample = pd.DataFrame({
'Age':[32],
'Pregnancy_Status':[1],
'Body_Temperature':[39],
'Pain_Severity':[0],
'Breathing_Difficulty':[1],
'Heart_Rate':[120],
'Chest_Pain':[1],
'Dizziness':[1],
'Emergency_Type':[5],
'Fever':[1]
})

result=model.predict(sample)

labels={
0:"High Risk",
1:"Low Risk",
2:"Medium Risk"
}

print("\nPATIENT DATA:")
print(sample)

print("\nAI Prediction:")
print(labels[result[0]])