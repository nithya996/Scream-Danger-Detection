import joblib
from utils import extract_features

model = joblib.load("model.pkl")

file_path = input("Enter audio file path: ")

features = extract_features(file_path)

if features is not None:
    prediction = model.predict([features])[0]

    if prediction == 1:
        print("🚨 Screaming Detected!")
    elif prediction == 2:
        print("⚠️ Dangerous Sound Detected!")
    else:
        print("✅ Normal Sound")
else:
    print("Error processing audio")