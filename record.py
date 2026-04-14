import sounddevice as sd
from scipy.io.wavfile import write
import joblib
from utils import extract_features

fs = 22050
seconds = 10

print("🎤 Recording...")
audio = sd.rec(int(seconds * fs), samplerate=fs, channels=1)
sd.wait()

write("test.wav", fs, audio)
print("Saved as test.wav")

model = joblib.load("model.pkl")

features = extract_features("test.wav")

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