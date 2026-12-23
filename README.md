Arabic Sentiment Analyzer (NLTK + TF-IDF + Logistic Regression)
مشروع عملي لتحليل مشاعر المراجعات العربية وتصنيفها إلى ثلاث فئات (Positive / Negative / Mixed) باستخدام أساسيات معالجة اللغات الطبيعية (NLP).
فكرة المشروع وما يطبّقه
استيراد البيانات: تحميل مجموعة المراجعات العربية مباشرة عبر مكتبة datasets من Hugging Face (استُخدمت عينة متوازنة من 5,000 مراجعة: 4,000 للتدريب و1,000 للاختبار).
تنظيف وتجهيز النصوص (Preprocessing):
إزالة الروابط وتوحيد أشكال الألف (إ أ آ ا -> ا) وحذف الرموز غير العربية باستخدام re.
التقطيع (word_tokenize)، حذف كلمات التوقف (stopwords) مع استثناء كلمات النفي لحفظ المعنى، والتجذير العربي (ISRIStemmer) عبر مكتبة NLTK.
تمثيل النصوص (Representation): تحويل النصوص إلى أرقام باستخدام TfidfVectorizer(max_features=5000, ngram_range=(1, 2)).
التصنيف (Classification): تدريب نموذج LogisticRegression(max_iter=1000).
البيانات المستخدمة
مجموعة بيانات Arabic 100k Reviews المتاحة على Hugging Face:
https://huggingface.co/datasets/2716omar/arabic-100k-reviews
النتائج الفعلية (على 1,000 مراجعة اختبار)
الفئة	Precision	Recall	F1-Score	Support
Mixed	0.55	0.51	0.53	333
Negative	0.66	0.68	0.67	328
Positive	0.65	0.68	0.66	339
Accuracy	—	—	0.62	1000
Macro Avg	0.62	0.62	0.62	1000
ملاحظة تحليلية
حقق النموذج أداءً جيداً في الفصل بين المراجعات الواضحة (Negative: 0.67 وPositive: 0.66).
الفئة الأصعب هي Mixed (0.53)، وهذا متوقع في نماذج TF-IDF لأن المراجعات المختلطة تحتوي على كلمات إيجابية وسلبية معاً في نفس الجملة، مما يتطلب نماذج تفهم السياق مثل Transformers.
مثال اختبار حي
الجملة: المنتج ممتاز جدا
التصنيف المتوقع: Positive
طريقة التشغيل
تثبيت المكاتب المطلوبة:
pip install pandas scikit-learn nltk datasets

تحميل حزم NLTK مرة واحدة فقط:
import nltk
nltk.download("stopwords")
nltk.download("punkt")
nltk.download("punkt_tab")

تشغيل دفتر العمل main.ipynb بالترتيب.
التطويرات القادمة
مقارنة الأداء مع وبدون ISRIStemmer وزيادة حجم البيانات إلى 20,000–100,000 مراجعة.
تجربة LinearSVC وMultinomialNB مع ضبط المعاملات عبر GridSearchCV.
مقارنة نموذج الأساس مع نموذج سياقي عربي من Hugging Face مثل CAMeLBERT أو AraBERT.
