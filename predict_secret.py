import pickle
import numpy as np
from scipy.fft import fft
from extractKeyStroke import extractKeyStroke as extract

with open('keystroke_model.pkl', 'rb') as f:
    mlp, le = pickle.load(f)

filepath = '/secret/secret0.wav' 

pushPeak, numClicks, keys = extract(
    filepath,
    maxClicks=100,
    threshold=10
)
# print(le.classes_)
print(f"Number of detected keystrokes: {numClicks}")

num_to_predict = 8
for i in range(num_to_predict):
    peak = pushPeak[i]  
    
    fft_peak = abs(fft(peak))  

    proba = mlp.predict_proba([fft_peak])[0]
    
    top3_indices = np.argsort(-proba)[:3]
    top3_labels = [le.classes_[idx] for idx in top3_indices]
    
    print(f"Keystroke {i+1}: Top-3 Predictions: {top3_labels}")
    predicted_letter = top3_labels[0]
    print(f"Predicted letter: {predicted_letter}")