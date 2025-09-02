import os
import torch
from transformers import MarianMTModel, MarianTokenizer
import logging
import time

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# تحديد المسارات
BASE_DIR = os.path.abspath("./custom_en_ar_model")
MODEL_DIR = os.path.join(BASE_DIR, "model")
TOKENIZER_DIR = os.path.join(BASE_DIR, "tokenizer")
SOURCE_MODEL = "Helsinki-NLP/opus-mt-en-ar"

# تهيئة المتغيرات العامة
model = None
tokenizer = None
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_loaded = False

# تحميل النموذج مرة واحدة
def load_model():
    global model, tokenizer, model_loaded
    
    # تحقق إذا كان النموذج محمّل بالفعل
    if model_loaded and model is not None and tokenizer is not None:
        logger.info("Model already loaded, reusing existing model")
        return True
        
    try:
        # تحقق من وجود النموذج المحلي
        if os.path.exists(MODEL_DIR) and os.path.exists(TOKENIZER_DIR):
            try:
                logger.info(f"Loading model from local path: {MODEL_DIR}")
                tokenizer = MarianTokenizer.from_pretrained(TOKENIZER_DIR)
                model = MarianMTModel.from_pretrained(MODEL_DIR)
                # نقل النموذج إلى الجهاز المناسب
                model.to(device)
                model_loaded = True
                logger.info(f"Model loaded successfully on device: {device}")
                return True
            except Exception as local_error:
                logger.warning(f"Error loading from local path: {str(local_error)}. Will try online source.")
        
        # استخدم النموذج من الإنترنت إذا لم يكن موجوداً محلياً أو حدث خطأ في التحميل
        logger.info(f"Loading model from online source: {SOURCE_MODEL}")
        try:
            tokenizer = MarianTokenizer.from_pretrained(SOURCE_MODEL)
            model = MarianMTModel.from_pretrained(SOURCE_MODEL)
            # نقل النموذج إلى الجهاز المناسب
            model.to(device)
            model_loaded = True
            logger.info(f"Model loaded successfully from online source on device: {device}")
            return True
        except Exception as online_error:
            logger.error(f"Error loading from online source: {str(online_error)}")
            model_loaded = False
            return False
    except Exception as e:
        logger.error(f"Error loading model: {str(e)}")
        model_loaded = False
        return False

# محاولة تحميل النموذج مباشرة عند استيراد الملف
try:
    load_model()
except Exception as e:
    logger.error(f"Initial model loading failed: {str(e)}")

def download_model(base_dir="./custom_en_ar_model"):
    """
    تنزيل وإعداد نموذج الترجمة من الإنترنت وحفظه محلياً
    """
    global model, tokenizer, model_loaded
    
    start_time = time.time()
    model_dir = os.path.join(base_dir, "model")
    tokenizer_dir = os.path.join(base_dir, "tokenizer")
    source_model = "Helsinki-NLP/opus-mt-en-ar"
    
    try:
        # إنشاء المجلدات إذا لم تكن موجودة
        os.makedirs(model_dir, exist_ok=True)
        os.makedirs(tokenizer_dir, exist_ok=True)
        
        logger.info(f"Starting model download process...")
        
        # تنزيل النموذج والمحلل
        temp_model = MarianMTModel.from_pretrained(source_model)
        temp_tokenizer = MarianTokenizer.from_pretrained(source_model)
        
        # حفظ النموذج والمحلل محلياً
        logger.info("Saving model files locally...")
        temp_model.save_pretrained(model_dir)
        temp_tokenizer.save_pretrained(tokenizer_dir)
        
        # إنشاء ملف تكوين
        with open(os.path.join(base_dir, "config.txt"), "w", encoding="utf-8") as f:
            f.write("Model: English-to-Arabic Translator\n")
            f.write("Created: " + time.strftime("%Y-%m-%d %H:%M:%S") + "\n")
            f.write("Source: " + source_model + "\n")
            
        elapsed_time = time.time() - start_time
        logger.info(f"Download complete! Elapsed time: {elapsed_time:.2f} seconds")
        
        # تحميل النموذج بعد التنزيل
        return load_model()
        
    except Exception as e:
        logger.error(f"Error downloading model: {str(e)}")
        return False

def translate_arabic(text):
    """
    ترجمة النص من الإنجليزية إلى العربية باستخدام النموذج المحمّل مسبقاً
    
    Args:
        text (str): النص بالإنجليزية المراد ترجمته
        
    Returns:
        str: النص المترجم إلى العربية، أو رسالة خطأ إذا فشلت الترجمة
    """
    global model, tokenizer, model_loaded
    
    # التحقق من وجود نص للترجمة
    if not text or text.strip() == "":
        return ""
    
    # محاولة تحميل النموذج إذا لم يكن محمّلاً
    if not model_loaded or model is None or tokenizer is None:
        if not load_model():
            return f"[فشل في تحميل نموذج الترجمة] {text}"
    
    # ترجمة النص
    try:
        # تحويل النص إلى تنسور
        inputs = tokenizer(text, return_tensors="pt").to(device)
        
        # إنشاء الترجمة
        with torch.no_grad():
            translated_ids = model.generate(**inputs)
        
        # فك الترميز
        translation = tokenizer.decode(translated_ids[0], skip_special_tokens=True)
        
        # تسجيل نجاح الترجمة
        logger.info(f"Translated: '{text}' -> '{translation}'")
        return translation
        
    except Exception as e:
        logger.error(f"Translation error: {str(e)}")
        # إعادة محاولة تحميل النموذج في المرة القادمة
        model_loaded = False
        return f"[خطأ في الترجمة] {text}"

# Example usage
if __name__ == "__main__":
    # اختبار نظام الترجمة
    print("\nTesting Arabic Translation System\n" + "-"*30)
    
    test_examples = [
        "Hello, how are you today?",
        "Machine translation is an interesting field.",
        "I hope this model works well for your needs."
    ]
    
    for example in test_examples:
        translation = translate_arabic(example)
        print(f"\nEnglish: {example}")
        print(f"Arabic:  {translation}")
        print("-"*30)