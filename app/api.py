# app/api.py
from flask import Flask, request, jsonify
from model_utils import predict_from_dict
import traceback

app = Flask(__name__)

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(force=True)
        if not isinstance(data, dict):
            return jsonify({"error":"JSON body must be an object"}), 400
        res = predict_from_dict(data)
        return jsonify(res)
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

@app.route("/", methods=["GET"])
def index():
    return jsonify({"service":"aws-config-recommender", "status":"running"})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
