import cv2
import numpy as np
from google.cloud import vision
import io

def preprocess_image_opencv(image_file_stream):
    """
    دالة مساعدة لمعالجة الصورة باستخدام OpenCV لزيادة دقة الـ OCR.
    تقوم بتحويل الصورة، إزالة الضوضاء، وتحسين التباين.
    """
    # 1. قراءة الصورة من مجرى الملفات (File Stream) وتحويلها لمصفوفة NumPy
    # هذا أسرع من حفظ الملف ثم قراءته
    file_bytes = np.asarray(bytearray(image_file_stream.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    if img is None:
        raise ValueError("Could not decode image provided.")

    # 2. تحويل الصورة إلى تدرج رمادي (Grayscale)
    # الألوان لا تفيد في التعرف على النصوص وغالباً ما تسبب تشتت للنظام
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 3. إزالة الضوضاء (Denoising)
    # استخدام GaussianBlur خفيف لتنعيم الخلفية دون تشويه حروف الكتابة
    denoised = cv2.GaussianBlur(gray, (5, 5), 0)

    # 4. تحسين التباين الذكي (CLAHE - Contrast Limited Adaptive Histogram Equalization)
    # هذه الخطوة جوهرية: تعالج مشاكل الإضاءة غير المتساوية (مثل ظلال اليد أو الهاتف)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced_img = clahe.apply(denoised)

    # (خطوة اختيارية) العتبة التكيفية (Adaptive Thresholding)
    # تحول الصورة إلى أبيض وأسود فقط. مفيدة جداً إذا كان الخط باهتاً
    # لكن أحياناً النماذج الحديثة (Deep Learning) تفضل الـ Grayscale الغني بالتفاصيل
    # سنكتفي بـ CLAHE لأنه أكثر أماناً مع Google Vision، ولكن يمكن تفعيل السطر التالي للتجربة:
    # final_img = cv2.adaptiveThreshold(enhanced_img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
    
    final_img = enhanced_img

    # 5. إعادة تشفير الصورة لإرسالها للـ API
    # نستخدم صيغة JPG مع ضغط خفيف للحفاظ على السرعة
    _, encoded_image = cv2.imencode('.jpg', final_img)
    
    return encoded_image.tobytes()

def detect_handwritten_text(image_file):
    """
    النسخة المحسنة: تستقبل ملف الصورة، تعالجه بـ OpenCV، ثم ترسله لـ Google Vision.
    """
    try:
        # الخطوة 1: المعالجة المسبقة للصورة (Preprocessing)
        # نعيد مؤشر الملف للبداية في حال تمت قراءته سابقاً
        image_file.seek(0)
        processed_content = preprocess_image_opencv(image_file)

        # الخطوة 2: إعداد طلب Google Vision
        client = vision.ImageAnnotatorClient()
        image = vision.Image(content=processed_content)

        # إعداد سياق الصورة (تلميحات اللغة)
        image_context = vision.ImageContext(
            language_hints=['ar'] # تلميح اللغة العربية إجباري
        )

        # الخطوة 3: الاستدعاء (DOCUMENT_TEXT_DETECTION هو الأفضل للخط اليدوي)
        response = client.document_text_detection(
            image=image,
            image_context=image_context
        )

        # التعامل مع الأخطاء القادمة من API
        if response.error.message:
            raise Exception(f'{response.error.message}')

        # استخراج النص الكامل
        full_text = response.full_text_annotation.text
        
        return full_text

    except Exception as e:
        print(f"Error in detect_handwritten_text: {e}")
        return None