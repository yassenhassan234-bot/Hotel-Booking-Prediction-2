# 🏨 Hotel Booking Cancellation & ADR Prediction

مشروع تعلّم آلي متكامل (End-to-End Machine Learning) يهدف إلى حل مشكلتين أساسيتين في قطاع الضيافة والفنادق باستخدام بيانات الحجوزات الفندقية (`hotel_bookings_v2.csv`):

1. **التصنيف (Classification):** التنبؤ باحتمالية إلغاء الحجز (`is_canceled`).
2. **الانحدار (Regression):** تقدير متوسط السعر اليومي للغرفة (`adr` - Average Daily Rate) للحجوزات المدفوعة (`adr > 0`).

---

## 👨‍💻 فريق العمل والمشرفون

* **إعداد:** ياسين حسن فرج محمد — كلية الذكاء الاصطناعي، جامعة كفر الشيخ (AI Track — MCC-KFS).
* **إشراف:** م. عبدالعزيز البنا، م. مازن.
* **التاريخ:** ديسمبر 2026.

---

## 📊 نظرة عامة على البيانات (Dataset Overview)

* **حجم البيانات قبل التنظيف:** `117,576` صفاً و `27` عموداً.
* **حجم البيانات بعد التنظيف وهندسة الميزات:** `84,850` صفاً و `35` عموداً (`24` عموداً رقمياً و `11` عموداً فئوياً) مع `0` قيم مفقودة.
* **المشكلات التي تمت معالجتها:**
  * إزالة `27,484` صفاً مكرراً بعد توحيد صياغة النصوص في `customer_type` (`strip().str.title()`) لاكتشاف التكرارات المخفية.
  * تعويض القيم المفقودة: `children` بـ `0`، `country` بـ `"Unknown"`، و `agent` بـ `0` (بعد إنشاء علم `has_agent`) وتحويله لمتغير فئوي.
  * استبدال القيمة `"Undefined"` في عمود `meal` بـ `"SC"`.
  * تصفية الصفوف غير المنطقية: استبعاد `"Undefined"` من `market_segment` و `distribution_channel`، وإبقاء الحجوزات ذات `total_guests > 0` و `adr` بين `0` و `500`.

### أبرز إحصاءات الاستكشاف (EDA Highlights)

* **نسبة الإلغاء (`is_canceled`):** `28%` حجوزات ملغاة مقابل `72%` غير ملغاة.
* **متوسط السعر اليومي (`adr`):** المتوسط `107.29`، الوسيط `99.0`، الانحراف المعياري `51.21`، والحد الأقصى `450.0`.
* **مدة الانتظار قبل الوصول (`lead_time`):** المتوسط `80.94` يوماً، والوسيط `51.0` يوماً.
* **الأكثر تكراراً:**
  * نوع الفندق: `City Hotel` (`51,948` حجزاً).
  * شهر الوصول: `August` (`11,005` حجزاً).
  * قناة الحجز: `TA/TO` (`67,758`)، وقطاع السوق: `Online TA` (`50,773`).
  * الدولة: `PRT` (`25,762` من أصل `178` دولة).
  * نوع العميل: `Transient` (`69,989`).

---

## 🛠️ هندسة الميزات (Feature Engineering)

تم تصميم دالة موحّدة `prepare_features` بحيث يُعاد استخدامها في مرحلتي التدريب والتنبؤ بنفس المنطق، وتقوم بإضافة **8 ميزات جديدة**:

1. `has_agent`: مؤشر ثنائي يوضح ما إذا كان الحجز عبر وكيل سفر أم لا.
2. `arrival_month_num`: الترتيب الرقمي لشهر الوصول (`1` إلى `12`).
3. `total_guests`: إجمالي عدد النزلاء (`adults + children + babies`).
4. `total_nights`: إجمالي عدد الليالي (`stays_in_weekend_nights + stays_in_week_nights`).
5. `is_family`: مؤشر ثنائي للحجوزات العائلية (وجود أطفال أو رضع).
6. `has_special_request`: مؤشر ثنائي لوجود طلبات خاصة من العميل.
7. `has_prev_cancel`: مؤشر ثنائي لوجود إلغاءات سابقة للعميل.
8. `is_peak_summer`: مؤشر ثنائي لموسم الذروة الصيفي.

---

## 🤖 النماذج والمقاييس (Modeling & Evaluation)

تم الاعتماد على مكتبة `scikit-learn` لبناء خطوط معالجة (`Pipeline` و `ColumnTransformer`) تشمل `OneHotEncoder` و `StandardScaler`:

* **نماذج التصنيف (`is_canceled`):**
  * `LogisticRegression`
  * `RandomForestClassifier`
  * `HistGradientBoostingClassifier`
  * **مقاييس التقييم:** `Accuracy`, `Precision`, `Recall`, `F1-Score`, `ROC-AUC`, `PR-AUC (Average Precision)`.
* **نماذج الانحدار (`adr`):**
  * `LinearRegression`
  * `RandomForestRegressor`
  * `HistGradientBoostingRegressor`
  * **مقاييس التقييم:** `MAE`, `RMSE`, `R²`.
* **أهمية الميزات:** تحليل تأثير المتغيرات باستخدام `permutation_importance`.

---

## 📁 هيكل المشروع (Project Structure)

```text
├── data/
│   └── hotel_bookings_v2.csv       # ملف البيانات الأصلي
├── models/                         # النماذج المحفوظة بصيغة joblib (إن وجدت)
├── notebook.ipynb                  # دفتر العمل (EDA, Cleaning, Modeling)
├── app.py                          # تطبيق Streamlit للتنبؤ التفاعلي (اختياري)
├── requirements.txt                # المكتبات المطلوبة لتشغيل المشروع
└── README.md                       # توثيق المشروع
```

---

## 🚀 طريقة التشغيل (Getting Started)

1. **استنساخ المستودع (Clone):**

   ```bash
   git clone <repository-url>
   cd <project-folder>
   ```

2. **تثبيت المتطلبات:**

   ```bash
   pip install -r requirements.txt
   ```

   *(المكتبات الأساسية: `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `joblib`, و `streamlit` لتشغيل التطبيق).*

3. **تشغيل الـ Notebook:** افتح الملف عبر Jupyter Notebook أو VS Code وقم بتشغيل الخلايا بالترتيب.

4. **تشغيل تطبيق التنبؤ (في حال استخدام Streamlit):**

   ```bash
   streamlit run app.py
   ```

---

## 💡 توصيات وتحسينات مستقبلية (Future Work)

* **تجنّب تسريب البيانات (Data Leakage):** التحقق من أثر متغير `assigned_room_type` في نموذج إلغاء الحجز (حيث يُعيَّن غالباً قرب موعد الوصول).
* **التعامل مع الفئات الكثيرة (High Cardinality):** استخدام `min_frequency` أو تقنيات ترميز بديلة لأعمدة مثل `agent` (`331` فئة) و `country` (`178` فئة).
* **التعامل مع القيم المتطرفة:** فحص تأثير القيم القصوى في `total_nights` و `days_in_waiting_list` و `previous_cancellations` على دقة النماذج الخطية ومقياس `RMSE`.
