import torch
from torchvision import transforms
from PIL import Image
from model import BluemarkFrequencyCNN, extract_frequency_features

def test_single_image(image_path, model_path='best_bluemark_model.pth'):
    # 1. Check if the image and model actually exist
    import os
    if not os.path.exists(image_path):
        print(f"❌ Error: Cannot find image at {image_path}")
        return
    if not os.path.exists(model_path):
        print(f"❌ Error: Cannot find model weights at {model_path}")
        return

    # 2. Setup the device and initialize a blank model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BluemarkFrequencyCNN(num_classes=3)
    
    # 3. Load your trained weights into the blank model
    # weights_only=True is a security best practice in modern PyTorch
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model = model.to(device)
    
    # CRITICAL: Set to evaluation mode to disable Dropout layers
    model.eval()

    # 4. Prepare the image (must match exactly what we did in training)
    base_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor()
    ])
    
    image = Image.open(image_path).convert('RGB')
    tensor_image = base_transform(image)
    
    # Apply the math (FFT) to expose the noise
    freq_features = extract_frequency_features(tensor_image)
    
    # Add a batch dimension since PyTorch always expects [Batch, Channels, Height, Width]
    # So [1, 256, 256] becomes [1, 1, 256, 256]
    input_batch = freq_features.unsqueeze(0).to(device)

    # 5. Make the prediction
    classes = ['Clean (No Bluemark)', 'Marked (Active Bluemark)', 'Scrubbed (Artifacts Detected)']
    
    with torch.no_grad():
        output = model(input_batch)
        # Get the index of the highest score
        _, predicted_idx = torch.max(output, 1)
        
    print(f"\n🔍 Analyzing: {image_path}")
    print(f"🧠 Prediction: {classes[predicted_idx.item()]}\n")

if __name__ == "__main__":
    # Test it on one of the dummy images you just generated!
    test_image_path = "dataset/marked/dummy_0.jpg" 
    
    test_single_image(test_image_path)