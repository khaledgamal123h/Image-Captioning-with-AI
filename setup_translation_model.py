import os
import sys
import logging
import time

# تكوين التسجيل
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# إضافة المسار الحالي إلى مسارات النظام
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# استيراد وحدة الترجمة المستخدمة في واجهة GUI
try:
    import translat
    logger.info("تم استيراد وحدة الترجمة بنجاح (translat.py)")
    
    # تحديد مسار الحفظ
    model_dir = "./custom_en_ar_model"
    logger.info(f"سيتم استخدام المجلد التالي لحفظ نموذج الترجمة: {os.path.abspath(model_dir)}")
    
    # تنزيل وإعداد النموذج
    logger.info("بدء تنزيل وإعداد نموذج الترجمة...")
    start_time = time.time()
    success = translat.download_model(base_dir=model_dir)
    elapsed_time = time.time() - start_time
    
    if success:
        logger.info(f"تم إعداد نموذج الترجمة بنجاح في: {os.path.abspath(model_dir)}")
        logger.info(f"استغرق الإعداد: {elapsed_time:.2f} ثانية")
        
        # التأكد من تحميل النموذج
        if not translat.model_loaded:
            logger.info("جاري تحميل نموذج الترجمة...")
            translat.load_model()
        
        if translat.model_loaded:
            logger.info("تم تحميل نموذج الترجمة بنجاح!")
            
            # اختبار النموذج
            test_examples = [
                "Hello, how are you today?",
                "This is an image captioning project.",
                "The cat is sitting on the mat."
            ]
            
            logger.info("اختبار نموذج الترجمة باستخدام أمثلة:")
            for example in test_examples:
                translation = translat.translate_arabic(example)
                logger.info(f"الإنجليزية: {example}")
                logger.info(f"العربية: {translation}")
                logger.info("-" * 50)
        else:
            logger.error("فشل في تحميل نموذج الترجمة بعد التنزيل!")
    else:
        logger.error("فشل في تنزيل وإعداد نموذج الترجمة!")
        
except Exception as e:
    logger.error(f"حدث خطأ: {str(e)}")
