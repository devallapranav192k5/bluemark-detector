import os
import numpy as np
from PIL import Image, ImageFilter
import io

def generate_carrier_wave(width, height, frequency=32, amplitude=20):
    """
    Creates a mathematical 2D sine wave. 
    This is our invisible 'radioactive' marker.
    """
    x = np.linspace(0, 2 * np.pi * frequency, width)
    y = np.linspace(0, 2 * np.pi * frequency, height)
    xx, yy = np.meshgrid(x, y)
    
    # Create a diagonal wave pattern
    wave = np.sin(xx) + np.cos(yy)
    
    # Scale to the desired amplitude (how visible the noise is)
    # amplitude=5 means pixel values only shift by max 5 out of 255 (invisible to humans)
    scaled_wave = (wave / 2.0) * amplitude
    return scaled_wave

def apply_bluemark_and_attacks():
    print("Initializing Radioactive Bluemark Embedding...")
    clean_dir = 'dataset/clean'
    marked_dir = 'dataset/marked'
    scrubbed_dir = 'dataset/scrubbed'
    
    if not os.path.exists(clean_dir) or len(os.listdir(clean_dir)) == 0:
        print("❌ Error: No images found in dataset/clean/")
        return

    for img_name in os.listdir(clean_dir):
        if not img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
            continue
            
        # 1. Load the authentic AI image
        img_path = os.path.join(clean_dir, img_name)
        original_img = Image.open(img_path).convert('RGB')
        
        # Convert to numpy array for mathematical manipulation
        img_array = np.array(original_img, dtype=np.float32)
        height, width, _ = img_array.shape
        
        # 2. MARK THE IMAGE (Inject the carrier wave)
        wave = generate_carrier_wave(width, height)
        # Apply the wave across all 3 RGB channels
        wave_3d = np.repeat(wave[:, :, np.newaxis], 3, axis=2)
        
        # Add the wave to the image and clip values to stay within valid 0-255 RGB range
        marked_array = np.clip(img_array + wave_3d, 0, 255).astype(np.uint8)
        marked_img = Image.fromarray(marked_array)
        
        # Save the marked image as PNG to perfectly preserve the mathematical wave
        base_name = os.path.splitext(img_name)[0]
        marked_img.save(os.path.join(marked_dir, f"{base_name}_marked.png"))
        
        # 3. SCRUB THE IMAGE (Simulate an attacker trying to destroy the mark)
        # Attack A: Gaussian Blur to smooth out the high-frequency wave
        blurred_img = marked_img.filter(ImageFilter.GaussianBlur(radius=1.5))
        
        # Attack B: Heavy JPEG Compression (destroys pixel-perfect data)
        # We save it to an in-memory buffer, compress it, and read it back out
        buffer = io.BytesIO()
        blurred_img.save(buffer, format="JPEG", quality=30) 
        buffer.seek(0)
        scrubbed_img = Image.open(buffer)
        
        # Save the final scrubbed image
        scrubbed_img.save(os.path.join(scrubbed_dir, f"{base_name}_scrubbed.jpg"))

    print(f"✅ Processing complete!")
    print(f"Check your dataset folders: The 'marked' images should look identical to 'clean' to your eyes.")

if __name__ == "__main__":
    apply_bluemark_and_attacks()