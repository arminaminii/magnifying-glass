# DocForensics (`v0.8`) — سامانهٔ تشخیص جعل اسناد (مسیر دو-سرعته Cascade + ممیزی معنایی اختیاری)

**DocForensics** یک پلتفرم کامل برای تحلیل و تشخیص جعل اسناد (تصویر و PDF) است که تمام فازهای **۰ تا ۶**، **۳ قانون مهندسی بهینه‌سازی بدون افت دقت** و **فاز ۸ اختیاری («ممیزی معنایی و حسابداری»)** را در یک معماری یکپارچه با پنل واحد ارائه می‌دهد.

---

## ویژگی‌ها و ارتقاهای کلیدی نسخهٔ `v0.8`

- **مسیر دو-سرعته (`backend/pipeline/cascade.py`):** اسناد سالم و کم‌ریسک از `fast_scan` عبور می‌کنند، اما تمام موارد مشکوک، مبالغ بالای آستانه، `UI-Wrap` و سهمیهٔ نمونه‌گیری تصادفی (۱۰ تا ۱۵٪؛ پیش‌فرض `0.12`) به‌صورت اجباری وارد `full_audit` می‌شوند تا هیچ افت دقتی روی جعل‌های ریز (`DIG-COPY`، `GLYPH`، `PRN-DEFECT`، `AI-GLYPH`) رخ ندهد.
- **پیش‌فیلتر با Recall بالا (`high_recall_candidate_filter`):** جداسازی پیش‌فیلتر `pHash + 64-D BoW` از حکم نهایی `SIFT + RANSAC` تا برش‌ها و چرخش‌های احتمالی پیش از تأیید هندسی حذف نشوند.
- **کش موقت بایت خام (`backend/pipeline/raw_cache.py`):** جلوگیری از واکشی تکراری تصویر خام از S3/SeaweedFS بین صف‌های Celery بدون افت دقت.
- **گیت رگرسیون و بنچمارک (`synthetic_lab/benchmark_cascade.py`):** مقایسهٔ `full_audit` و `fast_scan` با معیارهای `Recall`، `Micro-Forgery Recall`، `NPV`، `FPR` و `Avg Latency`.
- **فاز ۸ اختیاری («ممیزی معنایی و حسابداری»):** بخش کشویی در فرم آپلود پنل واحد (`frontend/templates/console.html` و `frontend/static/js/`) برای فعال‌سازی موردیِ بررسی تاریخ جلالی/میلادی، توالی زمانی/EDD، جمع اقلام فاکتور و کد ملی Mod-11 بدون تغییر در هستهٔ ۱۰۰٪ بدون OCR.

---

## معماری و ساختار پوشه‌ها

```text
doc-forensics-v0.8/
├── backend/
│   ├── config/                 # تنظیمات Django (local/prod)، Celery، ASGI/WSGI و URLها
│   ├── apps/
│   │   ├── accounts/           # احراز هویت و حساب‌های کاربری
│   │   ├── api/                # APIهای REST (Django REST Framework)
│   │   ├── dashboard/          # نماهای داشبورد و پنل
│   │   └── documents/          # مدل‌ها، مدیریت اسناد و تست‌ها
│   ├── pipeline/
│   │   ├── l0_audit/           # لایه ۰: ممیزی اولیه و فراداده
│   │   ├── l1_docsplit/        # لایه ۱: جداسازی و پردازش PDF/صفحه (DocSplit)
│   │   ├── l2_classical/       # لایه ۲: روش‌های کلاسیک جرم‌شناسی تصویر
│   │   ├── l3_deep/            # لایه ۳: مدل‌های یادگیری عمیق و دروازهٔ لایسنس
│   │   ├── l4_doc_specific/    # لایه ۴: تحلیل‌های مختص نوع سند
│   │   ├── l4_5_crossdoc/      # لایه ۴.۵: تطبیق میان‌سندی و حضور مهر/امضا
│   │   ├── l5_fusion/          # لایه ۵: ادغام امتیازها و سیاست تصمیم‌گیری
│   │   ├── cascade.py          # مسیر دو-سرعته (fast_scan / full_audit)
│   │   ├── raw_cache.py        # کش موقت بایت خام بین workerها
│   │   └── tasks.py            # تسک‌های Celery
│   └── manage.py
├── frontend/
│   ├── templates/              # console.html و صفحات auth/
│   └── static/                 # css/ و js/
├── triton_models/              # تنظیمات config.pbtxt، model_registry.json و اسکریپت خروجی ONNX/TRT
├── synthetic_lab/              # تولید داده مصنوعی، آموزش مدل fusion، بنچمارک و رگرسیون
├── docker/                     # Dockerfile، تنظیمات Nginx، Prometheus، pgvector و SeaweedFS
├── load_tests/                 # locustfile.py و run_triton_perf.sh
├── ops/                        # backup_restore.sh
├── docker-compose.yml          # استقرار کامل توسعه با Postgres/pgvector، Redis، SeaweedFS و Celery
├── docker-compose.prod.yml     # اورراید پروداکشن (Gunicorn/gevent + Nginx + Prometheus + Grafana + Triton)
├── requirements.txt            # وابستگی‌های اصلی پایتون
├── requirements-optional-dl.txt# پکیج‌های اختیاری GPU/ONNX/Triton/Locust
├── run_local.sh                # اجرای سریع روی لینوکس/مک
├── run_local.bat               # اجرای سریع روی ویندوز
└── .env.example                # نمونهٔ متغیرهای محیطی
```

---

## پیش‌نیازها

- **اجرای محلی (SQLite + Local Storage):** Python 3 (سازگار با `Django>=5.2,<5.3` و `numpy>=1.26,<3.0`)
- **اجرای Docker (پیشنهادی برای تست صف‌ها و ذخیرهٔ S3):** Docker و Docker Compose
- **اجرای GPU/Triton (اختیاری در پروداکشن):** NVIDIA Container Toolkit و وزن‌های تبدیل‌شده به ONNX/TensorRT

---

## ۱. اجرای سریع محلی (بدون Docker)

این حالت به‌صورت پیش‌فرض از **SQLite**، **ذخیره‌سازی محلی**، **Celery Eager** و بک‌اند استنتاج `local_stub` استفاده می‌کند.

### لینوکس / macOS
```bash
chmod +x run_local.sh
./run_local.sh
```

### ویندوز
```bat
run_local.bat
```

### اجرای دستی گام‌به‌گام
```bash
pip install -r requirements.txt
cp .env.example .env

# اختیاری: آموزش مدل fusion و اجرای بنچمارک و گیت رگرسیون
python synthetic_lab/train_fusion_model.py --out weights/fusion_model.joblib
python synthetic_lab/benchmark_cascade.py
python synthetic_lab/run_regression.py --model weights/fusion_model.joblib

cd backend
python manage.py makemigrations --noinput
python manage.py migrate
python manage.py seed_demo
python manage.py check
python manage.py test apps.documents
python manage.py runserver 0.0.0.0:8000
```

پس از اجرا، سرویس روی `http://localhost:8000` در دسترس است.

---

## ۲. اجرای توسعه با Docker Compose

این پیکربندی سرویس‌های زیر را بالا می‌آورد:
- `postgres` (`pgvector/pgvector:0.8.7-pg17` روی پورت `5432`)
- `redis` (روی پورت `6379`)
- `seaweedfs` (ذخیره‌سازی سازگار با S3 روی پورت‌های `9000`، `8888`، `9333`)
- `web` (سرور Django روی پورت `8000`)
- `worker_triage` (`queue_triage`، concurrency=2)
- `worker_cpu` (`queue_cpu`، concurrency=4)
- `worker_gpu` (`queue_gpu`، concurrency=1)
- `worker_fusion` (`queue_fusion`، concurrency=2)

```bash
cp .env.example .env
# پیش از اجرا، کلیدها و رمزهای عبور پیش‌فرض در .env را تغییر دهید
docker compose up --build
```

---

## ۳. اجرای پروداکشن (`docker-compose.prod.yml`)

اورراید پروداکشن وب‌اپ را با **Gunicorn + gevent** (۴ ورکر) پشت **Nginx** اجرا می‌کند و **Prometheus** (`127.0.0.1:9090`) و **Grafana** (`127.0.0.1:3000`) را نیز اضافه می‌کند.

```bash
cp .env.example .env
# تنظیم DJANGO_SECRET_KEY، رمزهای Postgres/SeaweedFS/Grafana و دامنه‌ها
docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d --build
```

### فعال‌سازی NVIDIA Triton (روی سرور GPU)
1. پکیج‌های اختیاری داخل `requirements-optional-dl.txt` (`onnxruntime-gpu`، `tritonclient` و ...) را در محیط تبدیل/استنتاج نصب کنید.
2. مدل‌ها را با `triton_models/export_to_onnx_trt.py` به ONNX/TensorRT تبدیل کرده و در `triton_models/<model_name>/1/` قرار دهید.
3. بلوک `triton` در `docker-compose.prod.yml` را از حالت کامنت خارج کنید.

> **نکتهٔ مهم لایسنس:** طبق `triton_models/model_registry.json`، وزن‌های پیش‌آموزش‌دیدهٔ **`catnet`** دارای مجوز `CC BY-NC 4.0` (غیرتجاری) هستند و در حالت تجاری تا زمان بازآموزی داخلی مسدود می‌شوند (`ALLOW_NONCOMMERCIAL_WEIGHTS=false`). همچنین پیش از استقرار تجاری، مجوز چک‌پوینت‌های `trufor` و `doctamper_adcd` را بازبینی کنید.

---

## ۴. رجیستری مدل‌های لایهٔ ۳ (`triton_models/model_registry.json`)

| مدل | نقش | ابعاد ورودی | شرط اجرا | وضعیت لایسنس وزن پیش‌آموزش‌دیده |
| --- | --- | --- | --- | --- |
| `trufor` | ماسک دستکاری پیکسلی و نقشهٔ اطمینان | `512x512` | `always` | Academic / Custom UNINA (نیازمند بررسی تجاری) |
| `catnet` | بررسی شبکهٔ DCT و JPEG | `512x512` | `jpeg_only` | `CC BY-NC 4.0` (غیرتجاری — نیازمند بازآموزی داخلی) |
| `safire` | جداسازی چندمنبعی تصویر | `512x512` | `suspicious_or_random_audit` | Code: Apache-2.0 / Weights: CC BY 4.0 |
| `doctamper_adcd` | تشخیص ویرایش ریز متن در اسناد فشرده | `512x512` | `always` | Apache-2.0 / Research (نیازمند ممیزی چک‌پوینت) |
| `universal_fake_detect` | تشخیص نواحی تولیدشده با Diffusion/AIGC | `224x224` | `always` | MIT / Apache-2.0 |
| `ai_glyph_01` | تشخیص اعوجاج حروف/گلیف فارسی تولیدی AI | `128x128` | `always` | داخلی (همراه fallback تحلیلی روی CPU) |

---

## ۵. راهنمای متغیرهای محیطی (`.env.example`)

| متغیر | مقدار پیش‌فرض | توضیح |
| --- | --- | --- |
| `DJANGO_SETTINGS_MODULE` | `config.settings.local` | در پروداکشن روی `config.settings.prod` قرار گیرد |
| `DJANGO_SECRET_KEY` | `change-me-...` | حتماً با مقدار تصادفی طولانی جایگزین شود |
| `DJANGO_DEBUG` | `true` | در پروداکشن حتماً `false` |
| `USE_SQLITE` | `true` | در Docker به‌صورت خودکار `false` می‌شود |
| `CELERY_TASK_ALWAYS_EAGER` | `true` | برای اجرای همزمان محلی بدون Redis/Worker |
| `STORAGE_BACKEND` | `local` | یا `s3` برای SeaweedFS/S3 |
| `INFERENCE_BACKEND` | `local_stub` | گزینه‌ها: `local_stub`، `onnx_local`، `triton` |
| `ENABLE_PHASE8_SEMANTIC_HOOK` | `false` | فعال‌سازی فاز ۸ («ممیزی معنایی و حسابداری») |
| `RANDOM_AUDIT_SAMPLE_RATE` | `0.12` | نرخ نمونه‌گیری تصادفی اجباری برای `full_audit` |
| `ALLOW_NONCOMMERCIAL_WEIGHTS` | `false` | کنترل گیت لایسنس وزن‌های غیرتجاری (مانند `catnet`) |
| `FUSION_POLICY_PROFILE` | `balanced` | گزینه‌ها: `balanced`، `strict_high_value`، `fast_triage` |
| `DRF_THROTTLE_ANON` / `USER` | `30/minute` / `240/minute` | محدودیت نرخ درخواست API |
| `ENABLE_HTTPS_HARDENING` | `true` | سخت‌سازی امنیتی HTTPS در فاز ۶ |
| `MAX_UPLOAD_SIZE_MB` | `25` | حداکثر حجم فایل آپلودی |

---

## ۶. تست، بنچمارک و عملیات

- **تست‌های واحد Django:**
  ```bash
  cd backend && python manage.py test apps.documents
  ```
- **بنچمارک و گیت رگرسیون (`synthetic_lab/`):**
  ```bash
  python synthetic_lab/benchmark_cascade.py
  python synthetic_lab/run_regression.py --model weights/fusion_model.joblib
  ```
- **تست بار (`load_tests/`):** فایل‌های `load_tests/locustfile.py` و `load_tests/run_triton_perf.sh` در دسترس هستند (برای Locust، `locust>=2.31,<3.0` را از `requirements-optional-dl.txt` نصب کنید).
- **پشتیبان‌گیری و بازیابی (`ops/`):** از اسکریپت `ops/backup_restore.sh` استفاده کنید.

---

## نکات امنیتی و بهداشت مخزن

- فایل `.gitignore` از کامیت شدن `.env`، دیتابیس‌های SQLite، داده‌ها و اسناد واقعی (`data/`، `samples/`، `*.pdf`، تصاویر)، وزن‌های مدل (`weights/`، `*.onnx`، `*.pt`، `*.plan` و...) و والیوم‌های Docker جلوگیری می‌کند.
- هرگز اسناد واقعی، کلیدهای API، یا فایل `.env` را در Git قرار ندهید.
