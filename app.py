import os
import io
import torch
from PIL import Image
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS

# Import your custom model architecture and FFT extraction logic from the src folder
from src.model import ResNet50FrequencyDetector, extract_frequency_features

# 1. Initialize Flask with explicitly defined static and template folders
app = Flask(__name__, static_folder='static', template_folder='templates')
CORS(app)

# 2. Device configuration (Defaults to CPU for Hugging Face Free Tier compatibility)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 3. Initialize and load the ResNet-50 model weights
try:
    # Ensure parameter arguments match your model.py setup if any are required
    model = ResNet50FrequencyDetector() 
    
    # weights_only=True enforces strict security standards during deserialization
    model.load_state_dict(torch.load('src/best_bluemark_model.pth', map_location=device, weights_only=True))
    model.to(device)
    model.eval()
    print("Model successfully loaded and ready for inference.")
except Exception as e:
    print(f"Warning: Could not load model. Ensure weights exist in 'src/'. Error: {e}")

# Define the classes based on your cryptographic threat model
CLASS_NAMES = ['Clean', 'Marked', 'Scrubbed']

# 4. Routing Logic
@app.route('/')
def home():
    """Serves the frontend UI from the templates directory."""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handles image uploads, frequency transformation, and deep learning inference."""
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded in the HTTP request.'}), 400
        
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected.'}), 400
        
    try:
        # Load the raw image stream
        img_bytes = file.read()
        image = Image.open(io.BytesIO(img_bytes)).convert('RGB')
        
        # Methodology Stage 2: Transform the spatial image into a 1-channel FFT magnitude spectrum
        input_tensor = extract_frequency_features(image)
        
        # Ensure the tensor has a batch dimension before feeding it to ResNet (shape: [1, 1, H, W])
        if len(input_tensor.shape) == 3:
            input_tensor = input_tensor.unsqueeze(0)
            
        input_tensor = input_tensor.to(device)
        
        # Methodology Stage 3: Deep Residual Feature Extraction
        with torch.no_grad():
            outputs = model(input_tensor)
            
            # Apply Softmax mathematical layer to convert raw logits into probability percentages
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            confidence, predicted_idx = torch.max(probabilities, 1)
            
            confidence_pct = confidence.item() * 100
            prediction_label = CLASS_NAMES[predicted_idx.item()]
            
            # Overfitting Safeguard: The 85% Confidence Threshold Matrix
            if confidence_pct < 85.0:
                prediction_label = "Inconclusive (Below Confidence Threshold)"
                
        # Send asynchronous JSON payload back to the frontend
        return jsonify({
            'prediction': prediction_label,
            'confidence': f"{confidence_pct:.2f}%"
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    # Binding to 0.0.0.0 ensures it runs properly inside Docker containers and cloud environments
    app.run(host='0.0.0.0', port=5000, debug=True)