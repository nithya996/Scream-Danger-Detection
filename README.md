# Scream and Dangerous Sound Detection

## Features

* Detects human screaming
* Detects dangerous sounds (siren, fire, glass breaking)
* Real-time microphone input

## Tech Used

* Python
* Librosa
* Machine Learning (Random Forest)

## Datasets Used

* **Human Screaming Dataset** (Kaggle)
* https://www.kaggle.com/datasets/whats2000/human-screaming-detection-dataset/data

  * Used for training scream vs normal detection

* **ESC-50 Environmental Sound Dataset**
* https://www.kaggle.com/code/salimhammadi07/esc-50-environmental-sound-classification

  * Used for extracting dangerous sounds like:

    * Siren
    * Glass breaking
    * Chainsaw
    * Fire (crackling)
    * Fireworks

## How It Works

* Extracts audio features using MFCC
* Trains a machine learning model to classify sounds
* Uses microphone input for real-time prediction

## Usage

1. Train the model:

   ```
   python train.py
   ```
2. Run real-time detection:

   ```
   python record.py
   ```
<img width="284" height="477" alt="image" src="https://github.com/user-attachments/assets/507a1adb-b50e-4cac-bca7-eb94363e179a" />

