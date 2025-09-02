import os
import sys
import tkinter as tk
from tkinter import filedialog, ttk, messagebox
from PIL import Image, ImageTk
import threading
import logging

# إضافة إطار قابل للتمرير
class ScrollableFrame(ttk.Frame):
    def __init__(self, container, *args, **kwargs):
        super().__init__(container, *args, **kwargs)
        
        # إنشاء كانفاس مع شريط تمرير
        self.canvas = tk.Canvas(self, borderwidth=0, highlightthickness=0)
        scrollbar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        
        # إنشاء إطار داخلي لوضع المحتوى فيه
        self.scrollable_frame = ttk.Frame(self.canvas)
        self.scrollable_frame.bind(
            "<Configure>",
            lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all"))
        )
        
        # إنشاء نافذة في الكانفاس لعرض الإطار
        self.canvas_frame = self.canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        
        # تكوين الكانفاس لتعديل عرض النافذة عند تغيير حجم الكانفاس
        self.canvas.bind('<Configure>', self._on_canvas_configure)
        
        # تمكين التمرير بعجلة الماوس
        self.canvas.bind('<Enter>', self._on_enter)
        self.canvas.bind('<Leave>', self._on_leave)
        
        # تنسيق الكانفاس وشريط التمرير
        self.canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        # ربط الكانفاس وشريط التمرير
        self.canvas.configure(yscrollcommand=scrollbar.set)
    
    def _on_canvas_configure(self, event):
        # تعديل عرض النافذة لتناسب عرض الكانفاس
        width = event.width
        self.canvas.itemconfig(self.canvas_frame, width=width)
    
    def _on_mousewheel(self, event):
        # التمرير بعجلة الماوس (يعمل على ويندوز)
        self.canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
    
    def _on_enter(self, event):
        # عند دخول مؤشر الماوس إلى منطقة الكانفاس
        if sys.platform.startswith('win'):
            self.canvas.bind_all("<MouseWheel>", self._on_mousewheel)
    
    def _on_leave(self, event):
        # عند خروج مؤشر الماوس من منطقة الكانفاس
        if sys.platform.startswith('win'):
            self.canvas.unbind_all("<MouseWheel>")

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# import functions from main project file
# we will use high level flexibility to handle imports
try:
    # try importing important functions from NLP_Project.py
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    from NLP_Project import predict_caption

    # import general variables from NLP_Project.py
    import NLP_Project
    nlp_module = NLP_Project
    
    # Import the custom model from generate_caption.py
    try:
        from generate_caption import load_models, generate_caption
        custom_model_available = True
        # Load models when application starts
        custom_caption_model, custom_tokenizer, custom_feature_extractor = load_models()
        print("Custom model from models folder loaded successfully")
    except Exception as e_custom:
        print(f"Error importing custom model: {str(e_custom)}")
        custom_model_available = False
    
    # try importing from model1.py
    try:
        import model1
        model1_module = model1
        model1_available = True
        print("model1 module loaded successfully")
    except Exception as e1:
        print(f"Error importing model1.py: {str(e1)}")
        model1_available = False
        
    # try importing from model2.py
    try:
        import model2
        model2_module = model2
        model2_available = True
        print("model2 module loaded successfully")
    except Exception as e2:
        print(f"Error importing model2.py: {str(e2)}")
        model2_available = False
        
    # Try to import transformer model
    transformer_available = False
    try:
        # First try to import the simple version
        import transformer_simple as transformer_module
        transformer_available = True
        print("Transformer model available (simple version)")
    except Exception as e:
        # If that fails, try the full version
        try:
            import model_transformer as transformer_module
            transformer_available = True
            print("Transformer model available (full version)")
        except Exception as e2:
            print(f"Transformer model not available: {str(e2)}")
            transformer_module = None
            
    # Import and setup the translation module (global for the module)
    global translat, translation_available
    translation_available = False
    translat = None
    
    # Update paths for translation model
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    
    # Override model paths directly to ensure correct loading
    os.environ["TRANSFORMERS_CACHE"] = os.path.join(os.path.dirname(os.path.abspath(__file__)), "custom_en_ar_model")
    
    try:
        print("Attempting to import translation system...")
        import translat
        
        # Override translation module paths
        translat.BASE_DIR = os.path.abspath("./custom_en_ar_model")
        translat.MODEL_DIR = os.path.join(translat.BASE_DIR, "model")
        translat.TOKENIZER_DIR = os.path.join(translat.BASE_DIR, "tokenizer")
        
        # Force model loading
        print("Attempting to load translation model...")
        load_success = translat.load_model()
        
        # Set global availability flag
        translation_available = translat.model_loaded and load_success
        
        if translation_available:
            print(f"Translation model loaded successfully from {translat.MODEL_DIR}")
        else:
            print("Translation model could not be loaded. Check that model files exist.")
            
    except Exception as e3:
        print(f"Error importing translation system: {str(e3)}")
        translat = None
        translation_available = False
except Exception as e:
    print(f"error importing NLP_Project.py: {str(e)}")
    messagebox.showerror("Error Importing", f"NLP_Project.py not found or import error: {str(e)}")
    sys.exit(1)

# Functions for translation
def translate_text(text, dest_lang='ar'):
    """استخدام نظام الترجمة المحسّن من ملف translat.py"""
    if not text:
        return ""
    if dest_lang != 'ar':
        return text
    
    # Use simple dictionary-based fallback if the model isn't available
    fallback_dict = {
        "a": "أ",
        "man": "رجل",
        "woman": "امرأة",
        "person": "شخص",
        "people": "أشخاص",
        "child": "طفل",
        "children": "أطفال",
        "dog": "كلب",
        "cat": "قطة",
        "house": "منزل",
        "car": "سيارة",
        "standing": "واقف",
        "walking": "يمشي",
        "running": "يجري",
        "sitting": "جالس",
        "playing": "يلعب",
        "eating": "يأكل",
        "riding": "يركب",
        "holding": "يمسك",
        "using": "يستخدم",
        "looking": "ينظر",
        "street": "شارع",
        "beach": "شاطئ",
        "field": "حقل",
        "mountain": "جبل",
        "water": "ماء",
        "food": "طعام",
        "with": "مع",
        "and": "و",
        "in": "في",
        "on": "على",
        "at": "في",
        "near": "قرب",
        "under": "تحت",
        "over": "فوق",
        "beside": "بجانب"
    }
    
    # First try to use the neural translation model
    global translat, translation_available
    
    # Try to use the professional translation model
    if translat is not None:
        try:
            # Force reload model if needed
            if not translation_available:
                translat.load_model()
                translation_available = translat.model_loaded
            
            if translation_available:
                # استدعاء دالة الترجمة المحسّنة
                logger.info(f"Using advanced translation model for: {text}")
                result = translat.translate_arabic(text)
                if result and len(result.strip()) > 0:
                    return result
                else:
                    logger.warning("Advanced translation returned empty result")
        except Exception as e:
            logger.error(f"Error using advanced translation: {str(e)}")
    
    # If model translation failed, use simple word-by-word translation as fallback
    try:
        logger.info(f"Using fallback dictionary translation for: {text}")
        words = text.lower().split()
        translated_words = []
        
        for word in words:
            # Remove punctuation
            clean_word = word.strip('.,:;!?"\'')
            
            # Lookup translation
            if clean_word in fallback_dict:
                translated_words.append(fallback_dict[clean_word])
            else:
                translated_words.append(clean_word)
        
        # Reverse for right-to-left reading
        translated_words.reverse()
        result = ' '.join(translated_words)
        
        return result + " [ترجمة بسيطة]"  # Note this is a simple translation
    except Exception as e:
        logger.error(f"Fallback translation failed: {str(e)}")
        return f"[فشلت الترجمة: {text}]"

# extract caption directly without display
def get_caption(image_path):
    try:
        # get image filename from path
        image_filename = os.path.basename(image_path)
        
        # ensure image is copied to correct directory if not already present
        target_image_path = os.path.join(nlp_module.BASE_DIR, 'Images', image_filename)
        
        # if image is not present in directory, copy it
        if not os.path.exists(target_image_path) and image_path != target_image_path:
            os.makedirs(os.path.join(nlp_module.BASE_DIR, 'Images'), exist_ok=True)
            import shutil
            shutil.copy2(image_path, target_image_path)
            print(f"image copied to {target_image_path}")
        
        # extract image id
        image_id = image_filename.split('.')[0]
        
        # First try to get caption from the original model
        caption = ""
        real_caption = ""
        error_msg = ""
        
        try:
            # extract new features for image
            print(f"extracting new features for image {image_filename}...")
            try:
                # load VGG16 model if not already loaded
                if not hasattr(nlp_module, 'vgg_model'):
                    from tensorflow.keras.applications.vgg16 import VGG16
                    from tensorflow.keras.models import Model
                    print("loading VGG16 model...")
                    nlp_module.vgg_model = VGG16()
                    nlp_module.vgg_model = Model(inputs=nlp_module.vgg_model.inputs, outputs=nlp_module.vgg_model.layers[-2].output)
                
                # load and preprocess image
                from tensorflow.keras.preprocessing.image import load_img, img_to_array
                from tensorflow.keras.applications.vgg16 import preprocess_input
                
                image = load_img(target_image_path, target_size=(224, 224))
                image = img_to_array(image)
                image = image.reshape((1, image.shape[0], image.shape[1], image.shape[2]))
                image = preprocess_input(image)
                
                # extract features
                image_features = nlp_module.vgg_model.predict(image, verbose=0)
                
                # predict caption
                y_pred = nlp_module.predict_caption(nlp_module.model, image_features, nlp_module.tokenizer, nlp_module.max_length)
                
                # clean caption
                caption = y_pred.replace('startseq', '').replace('endseq', '').strip()
                
                # display real caption if available
                if hasattr(nlp_module, 'mapping') and image_id in nlp_module.mapping:
                    real_caption = "\n".join(nlp_module.mapping[image_id])
                
            except Exception as extraction_error:
                print(f"Error during feature extraction in original model: {str(extraction_error)}")
                error_msg = str(extraction_error)
        
        except Exception as e:
            print(f"Error during caption generation in original model: {str(e)}")
            error_msg = str(e)
            
        # If original model failed or not available, try model1
        if ('model1_available' in globals() and model1_available and 
            (not caption or caption.startswith("error") or caption == "")):
            try:
                print("Trying model1 for caption generation...")
                model1_caption, model1_real_caption = model1_module.get_caption(target_image_path)
                
                # If model1 generated a caption, use it
                if model1_caption and not model1_caption.startswith("Error"):
                    caption = model1_caption
                    if not real_caption and model1_real_caption:
                        real_caption = model1_real_caption
                    print("Used model1 for caption generation")
            except Exception as model1_error:
                print(f"Error using model1: {str(model1_error)}")
                # Only use model1 error if we don't have a caption from the original model
                if not caption or caption.startswith("error"):
                    error_msg = f"{error_msg}\nModel1 error: {str(model1_error)}"
        
        # If still no caption, return error
        if not caption or caption == "":
            return f"Error during caption generation: {error_msg}", real_caption
            
        return caption, real_caption
    
    except Exception as e:
        print(f"error during caption generation: {str(e)}")
        return f"error during caption generation: {str(e)}", ""

# GUI interface
class ImageCaptionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Image Caption Generator")
        self.root.geometry("950x700") # عرض أكبر قليلاً لاستيعاب شريط التمرير
        
        # set style
        style = ttk.Style()
        style.configure("TButton", font=("Arial", 12))
        style.configure("TLabel", font=("Arial", 12))
        
        # variables
        self.image_path = tk.StringVar()
        # إعادة المتغيرات الضرورية للنماذج الأصلية، مع حذف النموذج الأفضل فقط
        self.original_caption = tk.StringVar()
        self.original_caption_arabic = tk.StringVar()
        self.real_caption = tk.StringVar()
        
        # Add new variables for model1 captions
        self.model1_caption = tk.StringVar()
        self.model1_caption_arabic = tk.StringVar()
        
        # Add new variables for model2 captions
        self.model2_caption = tk.StringVar()
        self.model2_caption_arabic = tk.StringVar()
        
        # Add new variables for transformer model captions
        self.transformer_caption = tk.StringVar()
        self.transformer_caption_arabic = tk.StringVar()
        
        # استخدام الإطار القابل للتمرير
        main_scroll = ScrollableFrame(root)
        main_scroll.pack(fill=tk.BOTH, expand=True)
        
        # إطار رئيسي داخل الإطار القابل للتمرير
        main_frame = ttk.Frame(main_scroll.scrollable_frame, padding="10")
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # add browse frame
        browse_frame = ttk.Frame(main_frame)
        browse_frame.pack(fill=tk.X, pady=10)
        
        ttk.Label(browse_frame, text="Select Image:").pack(side=tk.LEFT, padx=5)
        ttk.Entry(browse_frame, textvariable=self.image_path, width=60).pack(side=tk.LEFT, padx=5, fill=tk.X, expand=True)
        ttk.Button(browse_frame, text="Browse", command=self.browse_image).pack(side=tk.LEFT, padx=5)
        
        # add image frame
        self.image_frame = ttk.LabelFrame(main_frame, text="Image", padding="10")
        self.image_frame.pack(fill=tk.BOTH, expand=True, pady=10)
        
        self.image_label = ttk.Label(self.image_frame)
        self.image_label.pack(fill=tk.BOTH, expand=True)
        
        # add generate button frame
        button_frame = ttk.Frame(main_frame)
        button_frame.pack(fill=tk.X, pady=10)
        
        self.generate_button = ttk.Button(button_frame, text="Generate Caption", command=self.generate_caption_thread)
        self.generate_button.pack(pady=10)
        
        # add caption frame
        caption_frame = ttk.LabelFrame(main_frame, text="Caption", padding="10")
        caption_frame.pack(fill=tk.X, pady=10)
        
        # add progress bar
        self.progress_bar = ttk.Progressbar(caption_frame, mode="indeterminate")
        self.progress_bar.pack(fill=tk.X, pady=5)
        
        # Original model heading
        original_heading_frame = ttk.Frame(caption_frame)
        original_heading_frame.pack(fill=tk.X, pady=5)
        ttk.Label(original_heading_frame, text="وصف من النموذج الأول (NLP_Project.py):", font=("Arial", 12, "bold")).pack(side=tk.LEFT, padx=5)
        
        # Original model caption display
        original_en_frame = ttk.Frame(caption_frame)
        original_en_frame.pack(fill=tk.X, pady=5)
        ttk.Label(original_en_frame, text="English Caption:").pack(anchor=tk.W)
        self.original_label_en = ttk.Label(original_en_frame, textvariable=self.original_caption, wraplength=700)
        self.original_label_en.pack(fill=tk.X, pady=5)
        
        # Original model Arabic caption display
        original_ar_frame = ttk.Frame(caption_frame)
        original_ar_frame.pack(fill=tk.X, pady=5)
        ttk.Label(original_ar_frame, text="Arabic Caption:").pack(anchor=tk.W)
        self.original_label_ar = ttk.Label(original_ar_frame, textvariable=self.original_caption_arabic, wraplength=700)
        self.original_label_ar.pack(fill=tk.X, pady=5)
        
        # add separator
        ttk.Separator(caption_frame, orient="horizontal").pack(fill=tk.X, pady=10)
        
        # Model1 heading
        model1_heading_frame = ttk.Frame(caption_frame)
        model1_heading_frame.pack(fill=tk.X, pady=5)
        ttk.Label(model1_heading_frame, text="وصف من النموذج الثاني (model1.py):", font=("Arial", 12, "bold")).pack(side=tk.LEFT, padx=5)
        
        # Model1 caption display
        model1_en_frame = ttk.Frame(caption_frame)
        model1_en_frame.pack(fill=tk.X, pady=5)
        ttk.Label(model1_en_frame, text="English Caption:").pack(anchor=tk.W)
        self.model1_label_en = ttk.Label(model1_en_frame, textvariable=self.model1_caption, wraplength=700)
        self.model1_label_en.pack(fill=tk.X, pady=5)
        
        # Model1 Arabic caption display
        model1_ar_frame = ttk.Frame(caption_frame)
        model1_ar_frame.pack(fill=tk.X, pady=5)
        ttk.Label(model1_ar_frame, text="Arabic Caption:").pack(anchor=tk.W)
        self.model1_label_ar = ttk.Label(model1_ar_frame, textvariable=self.model1_caption_arabic, wraplength=700)
        self.model1_label_ar.pack(fill=tk.X, pady=5)
        
        # add separator
        ttk.Separator(caption_frame, orient="horizontal").pack(fill=tk.X, pady=10)
        
        # Model2 heading
        model2_heading_frame = ttk.Frame(caption_frame)
        model2_heading_frame.pack(fill=tk.X, pady=5)
        ttk.Label(model2_heading_frame, text="وصف من النموذج الثالث (model2.py):", font=("Arial", 12, "bold")).pack(side=tk.LEFT, padx=5)
        
        # Model2 caption display
        model2_en_frame = ttk.Frame(caption_frame)
        model2_en_frame.pack(fill=tk.X, pady=5)
        ttk.Label(model2_en_frame, text="English Caption:").pack(anchor=tk.W)
        self.model2_label_en = ttk.Label(model2_en_frame, textvariable=self.model2_caption, wraplength=700)
        self.model2_label_en.pack(fill=tk.X, pady=5)
        
        # Model2 Arabic caption display
        model2_ar_frame = ttk.Frame(caption_frame)
        model2_ar_frame.pack(fill=tk.X, pady=5)
        ttk.Label(model2_ar_frame, text="Arabic Caption:").pack(anchor=tk.W)
        self.model2_label_ar = ttk.Label(model2_ar_frame, textvariable=self.model2_caption_arabic, wraplength=700)
        self.model2_label_ar.pack(fill=tk.X, pady=5)
        
        # add separator
        ttk.Separator(caption_frame, orient="horizontal").pack(fill=tk.X, pady=10)
        
        # Transformer model heading
        transformer_heading_frame = ttk.Frame(caption_frame)
        transformer_heading_frame.pack(fill=tk.X, pady=5)
        ttk.Label(transformer_heading_frame, text="وصف من نموذج DenseNet201 + LSTM:", font=("Arial", 12, "bold")).pack(side=tk.LEFT, padx=5)
        
        # Transformer model caption display
        transformer_en_frame = ttk.Frame(caption_frame)
        transformer_en_frame.pack(fill=tk.X, pady=5)
        ttk.Label(transformer_en_frame, text="English Caption:").pack(anchor=tk.W)
        self.transformer_label_en = ttk.Label(transformer_en_frame, textvariable=self.transformer_caption, wraplength=700)
        self.transformer_label_en.pack(fill=tk.X, pady=5)
        
        # Transformer model Arabic caption display
        transformer_ar_frame = ttk.Frame(caption_frame)
        transformer_ar_frame.pack(fill=tk.X, pady=5)
        ttk.Label(transformer_ar_frame, text="Arabic Caption:").pack(anchor=tk.W)
        self.transformer_label_ar = ttk.Label(transformer_ar_frame, textvariable=self.transformer_caption_arabic, wraplength=700)
        self.transformer_label_ar.pack(fill=tk.X, pady=5)
        
        # add real caption display
        real_frame = ttk.Frame(caption_frame)
        real_frame.pack(fill=tk.X, pady=5)
        ttk.Label(real_frame, text="Real Caption (if available):").pack(anchor=tk.W)
        self.real_caption_label = ttk.Label(real_frame, textvariable=self.real_caption, wraplength=700)
        self.real_caption_label.pack(fill=tk.X, pady=5)
        
        # hide progress bar by default
        self.progress_bar.pack_forget()
    
    def browse_image(self):
        # set default directory
        default_dir = os.path.join(nlp_module.BASE_DIR, 'Images')
        if not os.path.exists(default_dir):
            default_dir = os.path.dirname(os.path.abspath(__file__))
        
        # open file dialog
        file_path = filedialog.askopenfilename(
            title="Select Image",
            initialdir=default_dir,
            filetypes=(
                ("Images", "*.jpg *.jpeg *.png *.gif *.bmp"),
                ("All Files", "*.*")
            )
        )
        
        if file_path:
            self.image_path.set(file_path)
            self.load_image(file_path)
    
    def load_image(self, image_path):
        try:
            # open image using PIL
            img = Image.open(image_path)
            
            # resize image for display
            window_width = self.image_frame.winfo_width()
            window_height = self.image_frame.winfo_height()
            
            if window_width <= 1 or window_height <= 1:
                window_width = 600
                window_height = 400
            
            img = self.resize_image(img, window_width, window_height)
            
            # convert image to tkinter format
            img_tk = ImageTk.PhotoImage(img)
            
            # display the image
            self.image_label.config(image=img_tk)
            self.image_label.image = img_tk  # Save reference to prevent garbage collection
        
        except Exception as e:
            messagebox.showerror("Error loading image", f"Failed to load image: {str(e)}")
    
    def resize_image(self, img, window_width, window_height):
        # Maintain aspect ratio
        width, height = img.size
        
        # calculate ratio
        ratio = min(window_width / width, window_height / height)
        new_width = int(width * ratio * 0.8)  # multiply by 0.8 to maintain margin
        new_height = int(height * ratio * 0.8)
        
        # resize image
        return img.resize((new_width, new_height), Image.Resampling.LANCZOS)
    
    def generate_caption_thread(self):
        """Run caption generation in a separate thread"""
        # disable button while generating
        self.generate_button.config(state=tk.DISABLED)
        
        # show progress bar
        self.progress_bar.pack(fill=tk.X, pady=5)
        self.progress_bar.start()
        
        # clear previous results first
        self.original_caption.set("")
        self.original_caption_arabic.set("")
        self.model1_caption.set("")
        self.model1_caption_arabic.set("")
        self.model2_caption.set("")
        self.model2_caption_arabic.set("")
        self.transformer_caption.set("")
        self.transformer_caption_arabic.set("")
        self.real_caption.set("")
        
        # create and start thread
        thread = threading.Thread(target=self._generate_caption)
        thread.daemon = True
        thread.start()
    
    def _generate_caption(self):
        """Generate caption for the selected image (internal method)"""
        # check if image is selected
        image_path = self.image_path.get()
        if not image_path:
            messagebox.showerror("Error", "Please select an image first")
            self.generate_button.config(state=tk.NORMAL)
            self.progress_bar.stop()
            self.progress_bar.pack_forget()
            return
        
        # check if image exists
        if not os.path.exists(image_path):
            messagebox.showerror("Error", "Selected image does not exist")
            self.generate_button.config(state=tk.NORMAL)
            self.progress_bar.stop()
            self.progress_bar.pack_forget()
            return
        
        try:
            # Always try to get captions from both models
            original_caption = ""
            model1_caption = ""
            model2_caption = ""
            real_caption = ""
            
            # Copy the image if needed (do this once for both models)
            image_filename = os.path.basename(image_path)
            image_id = image_filename.split('.')[0]
            target_image_path = os.path.join(nlp_module.BASE_DIR, 'Images', image_filename)
            
            if not os.path.exists(target_image_path) and image_path != target_image_path:
                os.makedirs(os.path.join(nlp_module.BASE_DIR, 'Images'), exist_ok=True)
                import shutil
                shutil.copy2(image_path, target_image_path)
                print(f"Image copied to: {target_image_path}")
            
            # Get caption from original model (NLP_Project.py)
            try:
                print("\n--- GETTING CAPTION FROM ORIGINAL MODEL ---")
                # Extract features and predict caption using original model
                if hasattr(nlp_module, 'model') and nlp_module.model is not None:
                    # Load VGG16 model if not already loaded
                    if not hasattr(nlp_module, 'vgg_model'):
                        from tensorflow.keras.applications.vgg16 import VGG16
                        from tensorflow.keras.models import Model
                        print("Loading VGG16 model for original caption model...")
                        nlp_module.vgg_model = VGG16()
                        nlp_module.vgg_model = Model(inputs=nlp_module.vgg_model.inputs, outputs=nlp_module.vgg_model.layers[-2].output)
                    
                    # Load and preprocess image
                    from tensorflow.keras.preprocessing.image import load_img, img_to_array
                    from tensorflow.keras.applications.vgg16 import preprocess_input
                    
                    image = load_img(target_image_path, target_size=(224, 224))
                    image = img_to_array(image)
                    image = image.reshape((1, image.shape[0], image.shape[1], image.shape[2]))
                    image = preprocess_input(image)
                    
                    # Extract features
                    print("Extracting features for original model...")
                    image_features = nlp_module.vgg_model.predict(image, verbose=0)
                    
                    # Predict caption
                    print("Generating caption with original model...")
                    y_pred = nlp_module.predict_caption(nlp_module.model, image_features, nlp_module.tokenizer, nlp_module.max_length)
                    
                    # Clean caption
                    original_caption = y_pred.replace('startseq', '').replace('endseq', '').strip()
                    print(f"Original model caption: {original_caption}")
                    
                    # Update GUI with original model caption
                    self.root.after(0, lambda: self.original_caption.set(original_caption))
                    
                    # Translate and update GUI
                    original_translated = translate_text(original_caption)
                    self.root.after(0, lambda: self.original_caption_arabic.set(original_translated))
                    
                    # Get real caption if available
                    if hasattr(nlp_module, 'mapping') and image_id in nlp_module.mapping:
                        real_caption = "\n".join(nlp_module.mapping[image_id])
                        self.root.after(0, lambda: self.real_caption.set(real_caption))
                else:
                    original_caption = "النموذج الأصلي غير متاح"
                    print("Original model not available")
                    self.root.after(0, lambda: self.original_caption.set(original_caption))
                    self.root.after(0, lambda: self.original_caption_arabic.set("النموذج الأصلي غير متاح"))
            except Exception as e:
                print(f"Error getting caption from original model: {str(e)}")
                original_caption = f"خطأ في النموذج الأصلي: {str(e)}"
                self.root.after(0, lambda: self.original_caption.set(original_caption))
                self.root.after(0, lambda: self.original_caption_arabic.set(original_caption))
            
            # Get caption from model1 (the second model)
            try:
                print("\n--- GETTING CAPTION FROM MODEL1 ---")
                if 'model1_available' in globals() and model1_available:
                    print("Generating caption with model1...")
                    model1_caption_result, model1_real_caption = model1_module.get_caption(image_path)
                    model1_caption = model1_caption_result if model1_caption_result else "فشل في توليد الوصف من النموذج الثاني"
                    print(f"Model1 caption: {model1_caption}")
                    
                    # Update GUI with model1 caption
                    self.root.after(0, lambda: self.model1_caption.set(model1_caption))
                    
                    # Translate and update GUI
                    model1_translated = translate_text(model1_caption)
                    self.root.after(0, lambda: self.model1_caption_arabic.set(model1_translated))
                    
                    # Use real caption from model1 if not already set
                    if not real_caption and model1_real_caption:
                        real_caption = model1_real_caption
                        self.root.after(0, lambda: self.real_caption.set(real_caption))
                else:
                    model1_caption = "النموذج الثاني غير متاح"
                    print("Model1 not available")
                    self.root.after(0, lambda: self.model1_caption.set(model1_caption))
                    self.root.after(0, lambda: self.model1_caption_arabic.set("النموذج الثاني غير متاح"))
            except Exception as e:
                print(f"Error getting caption from model1: {str(e)}")
                model1_caption = f"خطأ في النموذج الثاني: {str(e)}"
                self.root.after(0, lambda: self.model1_caption.set(model1_caption))
                self.root.after(0, lambda: self.model1_caption_arabic.set(model1_caption))
            
            # Get caption from model2 (the third model)
            try:
                print("\n--- GETTING CAPTION FROM MODEL2 ---")
                if 'model2_available' in globals() and model2_available:
                    print("Generating caption with model2...")
                    # Use model2's generate_caption function to get the caption
                    if hasattr(model2_module, 'generate_caption'):
                        try:
                            model2_caption = model2_module.generate_caption(image_filename)
                            print(f"Model2 caption: {model2_caption}")
                            
                            # Update GUI with model2 caption
                            self.root.after(0, lambda: self.model2_caption.set(model2_caption))
                            
                            # Translate and update GUI
                            model2_translated = translate_text(model2_caption)
                            self.root.after(0, lambda: self.model2_caption_arabic.set(model2_translated))
                        except Exception as model2_error:
                            print(f"Error from model2.generate_caption: {str(model2_error)}")
                            model2_caption = f"خطأ في تنفيذ وظيفة generate_caption: {str(model2_error)}"
                            self.root.after(0, lambda: self.model2_caption.set(model2_caption))
                            self.root.after(0, lambda: self.model2_caption_arabic.set(model2_caption))
                    else:
                        print("model2.generate_caption function not found")
                        model2_caption = "model2.generate_caption وظيفة غير موجودة"
                        self.root.after(0, lambda: self.model2_caption.set(model2_caption))
                        self.root.after(0, lambda: self.model2_caption_arabic.set(model2_caption))
                else:
                    model2_caption = "النموذج الثالث غير متاح"
                    print("Model2 not available")
            except Exception as e:
                print(f"Error getting caption from model2: {str(e)}")
                model2_caption = f"خطأ في النموذج الثالث: {str(e)}"
                self.root.after(0, lambda: self.model2_caption.set(model2_caption))
                self.root.after(0, lambda: self.model2_caption_arabic.set(model2_caption))
            
            # Instead of using Transformer model, we use Custom model from models folder
            print("\n--- USING CUSTOM MODEL INSTEAD OF TRANSFORMER ---")
            
            try:
                if custom_model_available:
                    print("Generating caption using Custom model from models folder...")
                    custom_caption = generate_caption(target_image_path, custom_caption_model, custom_tokenizer, custom_feature_extractor)
                    print(f"Custom model caption: {custom_caption}")
                    self.root.after(0, lambda: self.transformer_caption.set(custom_caption))
                    
                    # translate to Arabic if needed
                    if translation_available:
                        print("Translating custom model caption to Arabic...")
                        arabic_caption = translate_text(custom_caption)
                        print(f"Arabic custom model caption: {arabic_caption}")
                        self.root.after(0, lambda: self.transformer_caption_arabic.set(arabic_caption))
                    else:
                        self.root.after(0, lambda: self.transformer_caption_arabic.set(custom_caption))
                else:
                    print("Custom model from models folder not available")
                    custom_caption = "النموذج المخصص غير متاح"
                    self.root.after(0, lambda: self.transformer_caption.set(custom_caption))
                    self.root.after(0, lambda: self.transformer_caption_arabic.set("النموذج المخصص غير متاح"))
            except Exception as e:
                print(f"Error getting caption from Custom model: {str(e)}")
                custom_caption = f"خطأ في النموذج المخصص: {str(e)}"
                self.root.after(0, lambda: self.transformer_caption.set(custom_caption))
                self.root.after(0, lambda: self.transformer_caption_arabic.set(custom_caption))
            
        except Exception as e:
            error_message = f"خطأ في توليد الوصف: {str(e)}"
            print(f"Error: {str(e)}")
            messagebox.showerror("Error", error_message)
        # Enable the button again
        self.root.after(0, lambda: self.generate_button.config(state=tk.NORMAL))
        self.root.after(0, lambda: self.progress_bar.stop())
        self.root.after(0, lambda: self.progress_bar.pack_forget())
    
    def browse_image(self):
        # set default directory
        default_dir = os.path.join(nlp_module.BASE_DIR, 'Images')
        if not os.path.exists(default_dir):
            default_dir = os.path.dirname(os.path.abspath(__file__))
        
        # open file dialog
        file_path = filedialog.askopenfilename(
            title="Select Image",
            initialdir=default_dir,
            filetypes=(
                ("Images", "*.jpg *.jpeg *.png *.gif *.bmp"),
                ("All Files", "*.*")
            )
        )
        
        if file_path:
            self.image_path.set(file_path)
            self.load_image(file_path)
    
    def load_image(self, image_path):
        try:
            # open image using PIL
            img = Image.open(image_path)
            
            # resize image for display
            window_width = self.image_frame.winfo_width()
            window_height = self.image_frame.winfo_height()
            
            if window_width <= 1 or window_height <= 1:
                window_width = 600
                window_height = 400
            
            img = self.resize_image(img, window_width, window_height)
            
            # convert image to tkinter format
            img_tk = ImageTk.PhotoImage(img)
            
            # display the image
            self.image_label.config(image=img_tk)
            self.image_label.image = img_tk  # Save reference to prevent garbage collection
        
        except Exception as e:
            messagebox.showerror("Error loading image", f"Failed to load image: {str(e)}")
    
    def resize_image(self, img, window_width, window_height):
        # Maintain aspect ratio
        width, height = img.size
        
        # calculate ratio
        ratio = min(window_width / width, window_height / height)
        new_width = int(width * ratio * 0.8)  # multiply by 0.8 to maintain margin
        new_height = int(height * ratio * 0.8)
        
        # resize image
        return img.resize((new_width, new_height), Image.Resampling.LANCZOS)

# run the application
if __name__ == "__main__":
    try:
        # run the application
        root = tk.Tk()
        app = ImageCaptionApp(root)
        root.mainloop()
        
    except Exception as e:
        print(f"Error running application: {str(e)}")
