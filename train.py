import os
import numpy as np
from utils import extract_features
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib

DATASET_PATH = "Dataset"

X = []
y = []

# ESC decoder
decoder = {
0:'dog',14:'chirping_birds',36:'vacuum_cleaner',19:'thunderstorm',
30:'door_wood_knock',34:'can_opening',9:'crow',22:'clapping',
48:'fireworks',41:'chainsaw',47:'airplane',31:'mouse_click',
17:'pouring_water',45:'train',8:'sheep',15:'water_drops',
46:'church_bells',37:'clock_alarm',32:'keyboard_typing',
16:'wind',25:'footsteps',4:'frog',3:'cow',27:'brushing_teeth',
43:'car_horn',12:'crackling_fire',40:'helicopter',
29:'drinking_sipping',10:'rain',7:'insects',26:'laughing',
6:'hen',44:'engine',23:'breathing',20:'crying_baby',
49:'hand_saw',24:'coughing',39:'glass_breaking',
28:'snoring',18:'toilet_flush',2:'pig',
35:'washing_machine',38:'clock_tick',21:'sneezing',
1:'rooster',11:'sea_waves',42:'siren',
5:'cat',33:'door_wood_creaks',13:'crickets'
}

# TRUE dangerous sounds
dangerous_sounds = [
    'siren',
    'glass_breaking',
    'chainsaw',
    'fireworks',
    'crackling_fire'
]

# =========================
# 1. Load Screaming & Normal
# =========================
labels = {
    "NotScreaming": 0,
    "Screaming": 1
}

for folder in labels:
    folder_path = os.path.join(DATASET_PATH, folder)

    for file in os.listdir(folder_path):
        file_path = os.path.join(folder_path, file)

        features = extract_features(file_path)

        if features is not None:
            X.append(features)
            y.append(labels[folder])

            # 🔥 Boost screaming (important)
            if folder == "Screaming":
                X.append(features)
                y.append(1)

# =========================
# 2. Handle ESC (LIMITED)
# =========================
esc_path = os.path.join(DATASET_PATH, "ESC")

count = 0
limit = 500   # control ESC dominance

for file in os.listdir(esc_path):
    if count >= limit:
        break

    try:
        class_id = int(file.split("-")[-1].split(".")[0])
        sound_name = decoder[class_id]
    except:
        continue

    file_path = os.path.join(esc_path, file)
    features = extract_features(file_path)

    if features is not None:
        if sound_name in dangerous_sounds:
            y.append(2)  # Dangerous
        else:
            y.append(0)  # Normal

        X.append(features)
        count += 1

# =========================
# Train Model
# =========================
X = np.array(X)
y = np.array(y)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced"
)

model.fit(X_train, y_train)

print("Accuracy:", model.score(X_test, y_test))

joblib.dump(model, "model.pkl")
print("Model saved!")