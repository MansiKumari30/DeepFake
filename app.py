from flask import Flask, request, jsonify, render_template
from transformers import pipeline
from PIL import Image
import io

app = Flask(__name__)

# Loads a lightweight, pre-trained deepfake detection model
detector = pipeline("image-classification", model="dima806/deepfake_vs_real_image_detection")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    
    file = request.files["file"]
    image = Image.open(io.BytesIO(file.read())).convert("RGB")
    
    results = detector(image)
    top_prediction = results[0]
    
    return jsonify({
        "label": top_prediction["label"],
        "confidence": round(top_prediction["score"] * 100, 2)
    })

if __name__ == "__main__":
    app.run(debug=True, port=5000)