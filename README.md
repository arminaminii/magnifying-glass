# DocForensics (`v0.8`) — Magnifying Glass (ذره‌بین)

**DocForensics** (مخزن **`magnifying-glass`**) یک پلتفرم کامل برای تحلیل و تشخیص جعل اسناد (تصویر و PDF) است که تمام فازهای **۰ تا ۶**، **۳ قانون مهندسی بهینه‌سازی بدون افت دقت** و **فاز ۸ اختیاری («ممیزی معنایی و حسابداری»)** را در یک معماری یکپارچه با پنل واحد ارائه می‌دهد.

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
magnifying-glass/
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

## راهنمای گام‌به‌گام اجرا روی ویندوز (پیشنهادی)

این روش نیاز به Docker ندارد و با **SQLite**، **ذخیره‌سازی محلی**، **Celery Eager** و استنتاج `local_stub` روی سیستم ویندوز بالا می‌آید.

### گام ۱: نصب پیش‌نیازها
1. **Python 3.11 یا 3.12** را از سایت رسمی [python.org](https://www.python.org/downloads/windows/) دانلود و نصب کنید.
   > **مهم:** در صفحهٔ اول نصب Python، حتماً تیک **`Add python.exe to PATH`** را بزنید.
2. **Git for Windows** را از [git-scm.com](https://git-scm.com/download/win) نصب کنید.

### گام ۲: دریافت پروژه از گیت‌هاب
**PowerShell** یا **Command Prompt (CMD)** را باز کنید و دستورات زیر را بزنید:
```powershell
git clone https://github.com/arminaminii/magnifying-glass.git
cd magnifying-glass
```

### گام ۳: ساخت و فعال‌سازی محیط مجازی (`venv`)
در همان پنجرهٔ PowerShell:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
اگر در PowerShell خطای **Execution Policy** گرفتید، این دستور را یک بار بزنید و دوباره فعال کنید:
```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
.\.venv\Scripts\Activate.ps1
```
*(اگر از **CMD** استفاده می‌کنید، به‌جای دستور بالا بزنید: `.venv\Scripts\activate.bat`)*

### گام ۴: نصب وابستگی‌های پایتون
```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### گام ۵: ساخت فایل تنظیمات محیطی (`.env`)
```powershell
copy .env.example .env
```
*(یا در PowerShell: `Copy-Item .env.example .env`)*

برای اجرای محلی نیازی به تغییر مقادیر پیش‌فرض نیست، چون `USE_SQLITE=true`، `CELERY_TASK_ALWAYS_EAGER=true` و `STORAGE_BACKEND=local` تنظیم شده‌اند.

### گام ۶: آموزش مدل ادغام و اجرای بنچمارک (اختیاری ولی پیشنهادی)
```powershell
python synthetic_lab\train_fusion_model.py --out weights\fusion_model.joblib
python synthetic_lab\benchmark_cascade.py
python synthetic_lab\run_regression.py --model weights\fusion_model.joblib
```

### گام ۷: آماده‌سازی دیتابیس، اجرای تست‌ها و بالا آوردن سرور
```powershell
cd backend
python manage.py makemigrations --noinput
python manage.py migrate
python manage.py seed_demo
python manage.py check
python manage.py test apps.documents
python manage.py runserver 0.0.0.0:8000
```

حالا مرورگر را باز کنید و وارد آدرس زیر شوید:
- **`http://127.0.0.1:8000`** (یا `http://localhost:8000`)

### روش میان‌بر ویندوز (`run_local.bat`)
پس از انجام گام‌های ۱ تا ۴ (نصب وابستگی‌ها در `.venv`)، در دفعات بعدی کافی است فایل **`run_local.bat`** را داخل محیط مجازی فعال اجرا کنید تا به‌صورت خودکار `.env` (در صورت نبود)، `makemigrations`، `migrate`، `seed_demo` و `runserver` اجرا شوند.

### اجرای ویندوز با Docker Desktop (اختیاری — برای تست Postgres + Redis + SeaweedFS + Celery)
1. **Docker Desktop for Windows** (با بک‌اند WSL 2) را نصب و اجرا کنید.
2. در PowerShell داخل پوشهٔ پروژه:
   ```powershell
   Copy-Item .env.example .env
   docker compose up --build
   ```
3. پس از بالا آمدن کانتینرها، سرویس روی `http://localhost:8000` در دسترس است.

### رفع خطاهای رایج در ویندوز
- **`python is not recognized`:** هنگام نصب پایتون تیک `Add python.exe to PATH` زده نشده؛ پایتون را Repair/Modify کنید یا با `py` تست کنید (`py --version`).
- **`ExecutionPolicy` در PowerShell:** از `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` استفاده کنید یا پروژه را در CMD اجرا کنید.
- **پورت `8000` اشغال است:** سرور را روی پورت دیگری بالا بیاورید: `python manage.py runserver 0.0.0.0:8001`.
- **تنظیمات پس از کلون مجدد:** اگر قبلاً فایل `weights\fusion_model.joblib` ساخته نشده، حتماً دستور گام ۶ را بزنید یا مطمئن شوید `INFERENCE_BACKEND=local_stub` در `.env` فعال است.

---

## اجرای سریع محلی روی لینوکس / macOS

```bash
pip3 install -r requirements.txt
chmod +x run_local.sh
./run_local.sh
```

یا به‌صورت دستی:
```bash
cp .env.example .env
python3 synthetic_lab/train_fusion_model.py --out weights/fusion_model.joblib
python3 synthetic_lab/benchmark_cascade.py
python3 synthetic_lab/run_regression.py --model weights/fusion_model.joblib

cd backend
python3 manage.py makemigrations --noinput
python3 manage.py migrate
python3 manage.py seed_demo
python3 manage.py check
python3 manage.py test apps.documents
python3 manage.py runserver 0.0.0.0:8000
```

---

## اجرای توسعه با Docker Compose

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

## اجرای پروداکشن (`docker-compose.prod.yml`)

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

## رجیستری مدل‌های لایهٔ ۳ (`triton_models/model_registry.json`)

| مدل | نقش | ابعاد ورودی | شرط اجرا | وضعیت لایسنس وزن پیش‌آموزش‌دیده |
| --- | --- | --- | --- | --- |
| `trufor` | ماسک دستکاری پیکسلی و نقشهٔ اطمینان | `512x512` | `always` | Academic / Custom UNINA (نیازمند بررسی تجاری) |
| `catnet` | بررسی شبکهٔ DCT و JPEG | `512x512` | `jpeg_only` | `CC BY-NC 4.0` (غیرتجاری — نیازمند بازآموزی داخلی) |
| `safire` | جداسازی چندمنبعی تصویر | `512x512` | `suspicious_or_random_audit` | Code: Apache-2.0 / Weights: CC BY 4.0 |
| `doctamper_adcd` | تشخیص ویرایش ریز متن در اسناد فشرده | `512x512` | `always` | Apache-2.0 / Research (نیازمند ممیزی چک‌پوینت) |
| `universal_fake_detect` | تشخیص نواحی تولیدشده با Diffusion/AIGC | `224x224` | `always` | MIT / Apache-2.0 |
| `ai_glyph_01` | تشخیص اعوجاج حروف/گلیف فارسی تولیدی AI | `128x128` | `always` | داخلی (همراه fallback تحلیلی روی CPU) |

---

## راهنمای متغیرهای محیطی (`.env.example`)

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

## نتایج تأییدشدهٔ آزمایشگاه مصنوعی (`synthetic_lab/`)

- **آموزش مدل ادغام (`train_fusion_model.py`):** `261` نمونه (`136` مثبت، `125` منفی)، `brier_score: 0.00108`، `roc_auc: 1.0`، `f1_at_0_5: 1.0`.
- **بنچمارک دو-سرعته (`benchmark_cascade.py`):** `gate_passed: true`، `Recall=1.0` و `Micro-Forgery Recall=1.0` در هر دو مسیر با `FPR=0.0` و `16.94%` کاهش میانگین زمان اجرا (`796.5 ms` → `661.6 ms`).
- **گیت رگرسیون (`run_regression.py`):** ۲۱ سناریو (`TP=16`, `TN=5`, `FP=0`, `FN=0`)، `Precision=100%`، `Recall=100%`، `F1=100%`، `FPR=0%` و `LowConf=True`.

---

## نکات امنیتی و بهداشت مخزن

- فایل `.gitignore` از کامیت شدن `.env`، دیتابیس‌های SQLite، داده‌ها و اسناد واقعی (`data/`، `samples/`، `*.pdf`، تصاویر)، وزن‌های مدل (`weights/`، `*.onnx`، `*.pt`، `*.plan` و...) و والیوم‌های Docker جلوگیری می‌کند.
- هرگز اسناد واقعی، کلیدهای API، یا فایل `.env` را در Git قرار ندهید.
