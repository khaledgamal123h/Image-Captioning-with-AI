import os
import pickle
import json
import numpy as np
from tqdm import tqdm
from PIL import Image
import warnings

# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
warnings.filterwarnings('ignore')

# Try importing TensorFlow - import basic components with error handling
try:
    import tensorflow as tf
    print(f"TensorFlow version: {tf.__version__}")
    from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input
    from tensorflow.keras.preprocessing.image import load_img, img_to_array
    from tensorflow.keras.models import Model, load_model
    from tensorflow.keras.utils import to_categorical
    from tensorflow.keras.layers import Input, Dense, LSTM, Embedding, Add, Dropout
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    tf_available = True
except ImportError as e:
    print(f"WARNING: TensorFlow import error: {e}")
    tf_available = False

# Try importing transformers (required for BLIP model)
try:
    from transformers import BlipProcessor, BlipForConditionalGeneration
    import torch
    transformers_available = True
    print("Transformers library available - BLIP model supported")
except ImportError:
    transformers_available = False
    print("Transformers library not installed. BLIP model not available.")

# Define paths
BASE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
WORKING_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output')
MODEL1_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'model1')

# Create necessary directories if they don't exist
os.makedirs(BASE_DIR, exist_ok=True)
os.makedirs(os.path.join(BASE_DIR, 'Images'), exist_ok=True)
os.makedirs(WORKING_DIR, exist_ok=True)

print("Path for data:", BASE_DIR)
print("Path for processed files:", WORKING_DIR)
print("Path for model1:", MODEL1_DIR)

# Define paths for model1 files
model_file = os.path.join(MODEL1_DIR, 'tf_model.h5')
tokenizer_file = os.path.join(MODEL1_DIR, 'tokenizer.json')
vocab_file = os.path.join(MODEL1_DIR, 'vocab.txt')
config_file = os.path.join(MODEL1_DIR, 'config.json')

# Define paths for output files
features_file = os.path.join(WORKING_DIR, 'model1_features.pkl')
mapping_file = os.path.join(WORKING_DIR, 'model1_mapping.pkl')
params_file = os.path.join(WORKING_DIR, 'model1_params.pkl')
model_save_file = os.path.join(WORKING_DIR, 'model1_best_model.h5')

# Global variables for model and data
model = None
features = {}
tokenizer = None
mapping = {}
max_length = 35  # Default value
vocab_size = 0
vgg_model = None

# Specific variables for BLIP model
blip_processor = None
blip_model = None
using_blip = False

# Function to save data
def save_data(data, file_path):
    """Save data to pickle file"""
    with open(file_path, 'wb') as f:
        pickle.dump(data, f)
    print(f"Saved to {file_path}")

# Function to pad sequences 
def pad_sequences(sequences, maxlen):
    """Pad sequences to the same length"""
    if tf_available:
        return tf.keras.preprocessing.sequence.pad_sequences(sequences, maxlen=maxlen)
    else:
        # Basic padding implementation if TensorFlow is not available
        result = []
        for seq in sequences:
            if len(seq) > maxlen:
                result.append(seq[:maxlen])
            else:
                result.append([0] * (maxlen - len(seq)) + seq)
        return np.array(result)

# Function to load BLIP model
def load_blip_model():
    """Load BLIP image captioning model"""
    global blip_processor, blip_model, max_length, using_blip
    
    if not transformers_available:
        print("Transformers library not available. Cannot load BLIP model.")
        return False
    
    try:
        print("Loading BLIP model from model1 directory...")
        # Load the BLIP model directly from the model1 directory
        blip_processor = BlipProcessor.from_pretrained(MODEL1_DIR)
        blip_model = BlipForConditionalGeneration.from_pretrained(MODEL1_DIR)
        print("BLIP model loaded successfully!")
        
        # Get max_length from config file
        if os.path.exists(config_file):
            with open(config_file, 'r') as f:
                config = json.load(f)
                max_length = config.get('text_config', {}).get('max_length', 35)
        
        using_blip = True
        return True
    except Exception as e:
        print(f"Error loading BLIP model: {str(e)}")
        return False

# Function to get caption using BLIP model
def get_blip_caption(image_path):
    """Generate caption using BLIP model"""
    global blip_processor, blip_model
    
    if blip_processor is None or blip_model is None:
        print("BLIP processor or model not loaded, attempting to load...")
        if not load_blip_model():
            print("Failed to load BLIP model")
            return None
    
    try:
        print(f"Processing image with BLIP: {image_path}")
        # Load and process the image
        raw_image = Image.open(image_path).convert('RGB')
        print("Image loaded successfully")
        
        # Process image and generate caption
        print("Processing image with BLIP processor...")
        inputs = blip_processor(raw_image, return_tensors="pt")
        print("Image processed, generating caption...")
        with torch.no_grad():
            out = blip_model.generate(**inputs, max_length=int(max_length))
        
        # Decode caption
        print("Decoding caption...")
        caption = blip_processor.decode(out[0], skip_special_tokens=True)
        print(f"Caption decoded: {caption}")
        return caption
    except Exception as e:
        print(f"Error generating caption with BLIP: {str(e)}")
        import traceback
        traceback.print_exc()
        return None

# Function for simple backup captioning when transformers is not available
def simple_caption_generator(image_path):
    """Generate a simple caption based on the filename or basic image analysis"""
    try:
        import os
        import random
        
        # Get the filename without extension
        filename = os.path.basename(image_path).split('.')[0].lower()
        
        # List of potential objects that might be in images
        common_objects = ["person", "man", "woman", "child", "dog", "cat", "bird", "car", "building", 
                          "tree", "flower", "mountain", "beach", "ocean", "city", "street", "house", 
                          "food", "animal", "sky", "water", "sunset", "forest", "park", "garden"]
        
        # List of simple caption templates
        templates = [
            "This is a picture of {}.",
            "An image showing {}.",
            "A beautiful scene with {}.",
            "A photograph of {}.",
            "A view of {}.",
            "A {} in the foreground.",
            "This image depicts {}.",
            "A scene featuring {}.",
            "This picture shows {}."
        ]
        
        # Check if any common object name is in the filename
        found_objects = []
        for obj in common_objects:
            if obj in filename:
                found_objects.append(obj)
        
        # If no objects found in filename, pick a random one
        if not found_objects:
            # Try to analyze image colors to guess content
            try:
                img = Image.open(image_path)
                # Resize for faster processing
                img = img.resize((100, 100))
                # Convert to RGB if not already
                img = img.convert('RGB')
                
                # Get average color
                avg_color_per_row = np.average(np.array(img), axis=0)
                avg_color = np.average(avg_color_per_row, axis=0)
                r, g, b = avg_color
                
                # Simple color-based classification
                if b > max(r, g) + 30:  # Predominantly blue
                    found_objects.extend(["sky", "water", "ocean"])
                elif g > max(r, b) + 30:  # Predominantly green
                    found_objects.extend(["tree", "forest", "grass", "nature"])
                elif r > max(g, b) + 30:  # Predominantly red
                    found_objects.extend(["sunset", "flower", "red object"])
                
                # Check brightness
                brightness = (0.299 * r + 0.587 * g + 0.114 * b) / 255
                if brightness < 0.3:
                    found_objects.append("dark scene")
                elif brightness > 0.7:
                    found_objects.append("bright scene")
                
            except Exception as img_error:
                print(f"Error analyzing image: {str(img_error)}")
            
            # If still no objects, use random ones
            if not found_objects:
                found_objects = random.sample(common_objects, 2)
        
        # Create caption
        objects_str = " and ".join(found_objects[:2])  # Use at most 2 objects
        caption = random.choice(templates).format(objects_str)
        
        return caption
    except Exception as e:
        print(f"Error in simple caption generator: {str(e)}")
        return "An interesting image."

# Main function to get image caption
def get_caption(image_path):
    """Get caption for an image (to be used by GUI)"""
    global using_blip
    
    try:
        print(f"\n--- Getting caption for image: {image_path} ---")
        # Ensure image path exists
        if not os.path.exists(image_path):
            print(f"Image file not found: {image_path}")
            return "Error: Image file not found.", ""
        
        # Extract image ID (filename without extension)
        image_id = os.path.basename(image_path).split('.')[0]
        print(f"Image ID: {image_id}")
        
        # Try using BLIP model first
        if transformers_available:
            print("Transformers library available, attempting BLIP model...")
            caption = get_blip_caption(image_path)
            if caption:
                print(f"Successfully generated caption with BLIP: {caption}")
                # Get real caption if available
                real_caption = ""
                if mapping and image_id in mapping:
                    real_caption = "\n".join(mapping[image_id])
                return caption, real_caption
            else:
                print("Failed to generate caption with BLIP model")
        else:
            print("Transformers library not available")
        
        # If BLIP model fails or is not available, use our simple backup captioning
        print("Using simple caption generator as fallback...")
        simple_caption = simple_caption_generator(image_path)
        print(f"Generated simple caption: {simple_caption}")
        
        # Get real caption if available
        real_caption = ""
        if mapping and image_id in mapping:
            real_caption = "\n".join(mapping[image_id])
            
        return simple_caption, real_caption
        
    except Exception as e:
        print(f"Error in get_caption: {str(e)}")
        import traceback
        traceback.print_exc()
        return f"Error: {str(e)}", ""

# Initialize model on module import
print("Initializing model1...")
if transformers_available:
    load_blip_model()
else:
    print("Transformers not available. Only TensorFlow models can be used.")
    if not tf_available:
        print("WARNING: Neither transformers nor TensorFlow is available. No models can be loaded.")

# If this script is run directly
if __name__ == "__main__":
    # Test caption generation
    if blip_model is not None or model is not None:
        test_image = os.path.join(BASE_DIR, 'Images')
        if os.path.exists(test_image) and len(os.listdir(test_image)) > 0:
            test_image = os.path.join(test_image, os.listdir(test_image)[0])
            print(f"Testing with image: {test_image}")
            caption, real_caption = get_caption(test_image)
            print(f"Generated caption: {caption}")
            if real_caption:
                print(f"Real caption(s): {real_caption}")
        else:
            print("No test images available")
    else:
        print("No models loaded")
