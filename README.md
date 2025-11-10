# Acousitc emanation attack

## How it works

This acoustic emanation attack is a kind of side-channel attack. It takes the advantage of frequency variation of keys on a keyboard. Have you ever noticed the different sound of keys? This attack processes the audio of key strokes, passes the frequency feature to a neural network, and then reveals a secret by the typing sound of the secret.

## Set up environment

I have a yml file for setting up the environment in /environment/environment.yml . If you use miniconda, please run

`conda env create -f environment/environment.yml`

And then activate the environment

`conda activate acoustic`

You are also welcome to pip install each dependency. By the way, I use Python3, so if you use other Python version, you may install some other dependencies.

## Modify the directories

The data.zip file has all the audio files. My current idea is to separate the training data, testing data, and secret audio in different folder.

After unzip the file (data.zip), please move secret audio to /secret, training audio to /training, testing audio to /testing. You are also welcome to modify the file path in Python files, if you prefer other file path settings.

## Run the program

The given audio files need preprocessing. We need to convert time domain to frequency domain. We also need to extract strokes from the audio files. I have the corresponding code in preprocessing.py Please run

`python3 preprocessing.py`

Next, we need to train the neural networks. I have the code in trainer.py . Please run

`python3 trainer.py`.

After that, to get the prediction result, please run

`python3 predict_secret.py`

It will preprocess the audio file of the secret, pass the secret data to the trained model, and deliver the prediction of the secret.
