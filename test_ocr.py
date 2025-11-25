import os
import argparse
from detect_handwritten_text import detect_handwritten_text
# ملاحظة: سنفترض أن الدوال المحدثة (preprocess_image_opencv و detect_handwritten_text) موجودة في ملف detect_handwritten_text.py
# إذا كانت جميع الدوال في app.py، قم بتغيير الاستيراد إلى: from app import detect_handwritten_text

def run_ocr_test():
    """
    يستقبل مسار الصورة من سطر الأوامر ويطبع النص المستخرج.
    """
    # 1. إعداد Parser لاستقبال مسار الصورة (اختياري، يوجد مسار افتراضي)
    parser = argparse.ArgumentParser(description="Test Google Cloud Vision OCR for Arabic Handwriting.")
    parser.add_argument('image_path', nargs='?', default='data/test_images/handwritten_arabic_1.jpg',
                        help="The file path to the image you want to test. (optional)")
    args = parser.parse_args()

    image_path = args.image_path

    # 2. التحقق من وجود ملف المصادقة (مهم جداً لنجاح الاتصال بـ Google Cloud)
    if "GOOGLE_APPLICATION_CREDENTIALS" not in os.environ:
        print("⚠️ تنبيه: لم يتم تعيين متغير البيئة GOOGLE_APPLICATION_CREDENTIALS.")
        print("الرجاء تعيينه ليحتوي على مسار ملف مفتاح الخدمة JSON الخاص بك.")
        return

    if not os.path.exists(image_path):
        print(f"❌ خطأ: لم يتم العثور على الملف في المسار المحدد: {image_path}")
        return

    # 3. فتح ملف الصورة كملف ثنائي (Stream)
    print(f"🚀 بدء معالجة الصورة: {image_path}")
    
    # فتح الملف في وضع القراءة الثنائية
    with open(image_path, 'rb') as image_file:
        
        # 4. استدعاء الدالة وتحويل النص
        recognized_text = detect_handwritten_text(image_file)

    # 5. طباعة النتائج
    print("\n" + "="*50)
    if recognized_text:
        print("✅ تم الاستخراج بنجاح (النص المعترف به):")
        print("-" * 50)
        print(recognized_text)
        print("-" * 50)
    else:
        print("❌ فشل الاستخراج. (راجع إعدادات Google Cloud Vision).")
    print("="*50)

if __name__ == '__main__':
    run_ocr_test()