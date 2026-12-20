from flask import Flask, request, jsonify
import pickle
import numpy as np
from pathlib import Path

MODEL_PATH = Path(__file__).parent.parent / 'models' / 'model.pkl'

with open(MODEL_PATH, 'rb') as pkl_file:
    model = pickle.load(pkl_file)


app = Flask(__name__)

@app.route('/predict', methods=['POST'])
def predict():
    features = np.array(request.json)
    features = features.reshape(1, 4)
    prediction = model.predict(features)
    return  jsonify({'prediction': prediction[0]})  

if __name__ == '__main__':
    app.run(host='localhost', port=5000)