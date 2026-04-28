from flask import Flask, request, jsonify
import numpy as np
import tensorflow as tf
import pickle

app = Flask(__name__)
model = tf.keras.models.load_model('models/ids_model.h5')
scaler = pickle.load(open('models/scaler.pkl', 'rb'))

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json['features']  # expect 41-dim list
    features = np.array(data).reshape(1, -1)
    features_scaled = scaler.transform(features)
    features_scaled = features_scaled.reshape(1, features_scaled.shape[1], 1)
    pred = model.predict(features_scaled)[0][0]
    return jsonify({'anomaly': bool(pred > 0.5), 'confidence': float(pred)})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)