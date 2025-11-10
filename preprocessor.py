import os
import numpy as np
import pickle
from scipy.fft import fft
import soundfile as sf
import math

from extractKeyStroke import extractKeyStroke as extract

dataPath = "/training"
dataPathTest = "/testing"


def prepare_data(folder, suffix):
    X = []
    y = []
    for filename in sorted(os.listdir(folder)):
        if filename.endswith(suffix):
            filepath = os.path.join(folder, filename)
            label = filename.replace('.wav', '').replace('-test', '')
            # if suffix == '.wav' and label.endswith('-test'):
            #     continue
            
            print(f"Processing {filename}...")
            
            try:
                pushPeak, numClicks, keys = extract(
                    filepath,
                    maxClicks=100,
                    threshold=15
                )
                
                for i in range(numClicks):
                    peak = pushPeak[i] 

                    fft_peak = abs(fft(peak)) 
                    
                    X.append(fft_peak)
                    y.append(label)
            
            except Exception as e:
                print("Error at file:", filename)

    X = np.array(X) 
    y = np.array(y)
    return X, y

if __name__ == '__main__':
    X_train, y_train = prepare_data(dataPath, '.wav')
    X_test, y_test = prepare_data(dataPathTest, '-test.wav')

    with open('training_data_train.pkl', 'wb') as f:
        pickle.dump((X_train, y_train), f)

    with open('training_data_test.pkl', 'wb') as f:
        pickle.dump((X_test, y_test), f)