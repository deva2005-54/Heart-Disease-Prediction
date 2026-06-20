from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import numpy as np

app = Flask(__name__)
CORS(app)

model = pickle.load(open("heart_model.pkl", "rb"))

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json

    values = np.array([
        data["age"],
        data["sex"],
        data["cp"],
        data["trestbps"],
        data["chol"],
        data["fbs"],
        data["restecg"],
        data["thalach"],
        data["exang"],
        data["oldpeak"],
        data["slope"],
        data["ca"],
        data["thal"]
    ]).reshape(1, -1)

    result = model.predict(values)[0]

    if result == 1:
        return jsonify({"prediction": "Heart Disease Detected"})
    else:
        return jsonify({"prediction": "No Heart Disease"})
        
if __name__ == "__main__":
    app.run(debug=True)
