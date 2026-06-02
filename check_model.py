import pickle

x = pickle.load(open("best_emergency_model.pkl","rb"))

print("Loaded object type:")
print(type(x))