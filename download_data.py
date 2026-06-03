import os
from datasets import load_dataset

def download_real_ai_dataset(num_images=100):
    print(f"Connecting to DiffusionDB...")
    print(f"Downloading {num_images} authentic AI-generated images...")
    
    # Ensure the directories exist just in case
    os.makedirs('dataset/clean', exist_ok=True)
    os.makedirs('dataset/marked', exist_ok=True)
    os.makedirs('dataset/scrubbed', exist_ok=True)

    # Load a streaming subset of DiffusionDB (authentic Stable Diffusion images)
    # Streaming=True means it won't try to download the entire database to your RAM
    dataset = load_dataset("poloclub/diffusiondb", "2m_first_1k", split="train", streaming=True, trust_remote_code=True)
    
    count = 0
    for item in dataset:
        if count >= num_images:
            break
            
        image = item['image']
        
        # Standardize to RGB and save as PNG to preserve high-frequency details
        image = image.convert('RGB')
        image.save(f"dataset/clean/real_ai_{count}.png")
        count += 1
        
        if count % 20 == 0:
            print(f"Saved {count}/{num_images} clean images...")
            
    print("\n✅ Download complete! Your dataset/clean folder is populated.")

if __name__ == "__main__":
    download_real_ai_dataset(num_images=100)