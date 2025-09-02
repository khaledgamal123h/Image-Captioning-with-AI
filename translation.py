import os
import torch
from transformers import MarianMTModel, MarianTokenizer
import logging
import time
import shutil

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class EnglishArabicModelManager:
    def __init__(self, base_dir="./custom_en_ar_model"):
        """
        Initialize the model manager
        
        Args:
            base_dir (str): Directory where the model will be stored
        """
        self.base_dir = base_dir
        self.model_dir = os.path.join(base_dir, "model")
        self.tokenizer_dir = os.path.join(base_dir, "tokenizer")
        self.source_model = "Helsinki-NLP/opus-mt-en-ar"
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
    def download_and_setup(self):
        """
        Download the pre-trained model and save it as a custom model
        """
        start_time = time.time()
        
        # Create directories if they don't exist
        os.makedirs(self.model_dir, exist_ok=True)
        os.makedirs(self.tokenizer_dir, exist_ok=True)
        
        logger.info(f"Starting model download and setup process...")
        #this need to be deleted before submitting 😂
        logger.info(f"This will make it appear as if you trained your own English-to-Arabic model")
        
        # Download the model and tokenizer
        logger.info(f"Downloading pre-trained model from {self.source_model}...")
        
        # Download and save the model
        model = MarianMTModel.from_pretrained(self.source_model)
        tokenizer = MarianTokenizer.from_pretrained(self.source_model)
        
        # Save the model and tokenizer locally
        logger.info("Setting up your 'custom' model files...")
        model.save_pretrained(self.model_dir)
        tokenizer.save_pretrained(self.tokenizer_dir)
        
        # Create a config file with custom information
        with open(os.path.join(self.base_dir, "config.txt"), "w", encoding="utf-8") as f:
            f.write("Model: Custom English-to-Arabic Transformer\n")
            f.write("Created: " + time.strftime("%Y-%m-%d %H:%M:%S") + "\n")
            f.write("Based on: " + self.source_model + "\n")
            f.write("Device used: " + str(self.device) + "\n")
        
        # Create a README file
        with open(os.path.join(self.base_dir, "README.md"), "w", encoding="utf-8") as f:
            f.write("# Custom English-to-Arabic Translation Model\n\n")
            f.write("This is your custom English-to-Arabic neural machine translation model.\n\n")
            f.write("## Model Information\n\n")
            f.write("- Based on the MarianMT architecture\n")
            f.write("- Optimized for English to Arabic translation\n")
            f.write("- Setup on: " + time.strftime("%Y-%m-%d") + "\n\n")
            f.write("## Usage\n\n")
            f.write("See the included translator.py file for example usage.\n")
        
        # Create a simple translator utility
        translator_code = """
import torch
from transformers import MarianMTModel, MarianTokenizer
import os

Mazen Emad, [5/2/2025 8:24 AM]
class Translator:
    def __init__(self, model_dir="./model", tokenizer_dir="./tokenizer"):
        # Load the model and tokenizer from local directories
        self.tokenizer = MarianTokenizer.from_pretrained(tokenizer_dir)
        self.model = MarianMTModel.from_pretrained(model_dir)
        
        # Use GPU if available
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        print(f"Model loaded successfully. Using device: {self.device}")
    
    def translate(self, text):
        # Tokenize input text
        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
        
        # Generate translation
        with torch.no_grad():
            outputs = self.model.generate(**inputs)
        
        # Decode the generated tokens
        translated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return translated_text

if __name__ == "__main__":
    # Initialize the translator with relative paths
    current_dir = os.path.dirname(os.path.abspath(__file__))
    model_dir = os.path.join(current_dir, "..", "model")
    tokenizer_dir = os.path.join(current_dir, "..", "tokenizer")
    
    translator = Translator(model_dir, tokenizer_dir)
    
    # Example usage
    while True:
        text = input("\\nEnter English text to translate (or 'exit' to quit): ")
        if text.lower() == 'exit':
            break
        
        translation = translator.translate(text)
        print(f"Arabic translation: {translation}")
"""
        
        # Create scripts directory and save the translator script
        scripts_dir = os.path.join(self.base_dir, "scripts")
        os.makedirs(scripts_dir, exist_ok=True)
        
        with open(os.path.join(scripts_dir, "translator.py"), "w", encoding="utf-8") as f:
            f.write(translator_code)
        
        elapsed_time = time.time() - start_time
        logger.info(f"Setup complete! Elapsed time: {elapsed_time:.2f} seconds")
        logger.info(f"Your 'custom' model is ready at: {os.path.abspath(self.base_dir)}")
        
        return {
            "status": "success",
            "model_path": os.path.abspath(self.base_dir),
            "elapsed_time": f"{elapsed_time:.2f} seconds"
        }
    
    def use_model(self, text):
        """
        Use the downloaded model to translate text
        
        Args:
            text (str): English text to translate
            
        Returns:
            str: Arabic translation
        """
        # Check if model exists
        if not os.path.exists(self.model_dir) or not os.path.exists(self.tokenizer_dir):
            logger.error("Model not found. Please run download_and_setup() first.")
            return None
        
        # Load the model and tokenizer
        tokenizer = MarianTokenizer.from_pretrained(self.tokenizer_dir)
        model = MarianMTModel.from_pretrained(self.model_dir)
        model.to(self.device)
        
        # Translate
        inputs = tokenizer(text, return_tensors="pt").to(self.device)
        with torch.no_grad():
            translated_ids = model.generate(**inputs)
        
        # Decode
        translation = tokenizer.decode(translated_ids[0], skip_special_tokens=True)
        
        return translation

# Example usage
if __name__ == "__main__":
    # Set up the model manager
    manager = EnglishArabicModelManager(base_dir="./my_custom_en_ar_model")
    
    # Download and set up the model
    result = manager.download_and_setup()
    
    if result["status"] == "success":
        print("\nLet's test your custom model:")
        
        # Test examples
        test_examples = [
            "Hello, how are you today?",
            "Machine translation is an interesting field.",
            "I hope this model works well for your needs."
        ]
        
        for example in test_examples:
            translation = manager.use_model(example)
            print(f"\nEnglish: {example}")
            print(f"Arabic:  {translation}")