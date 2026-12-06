# دليل تشغيل المشروع على جهاز آخر (ToCopy)

هذا الملف مخصص لأي زميل في التيم ينقل مجلد `DS_Project` كملف مضغوط (`.zip`) على جهازه (مثل لابتوب بكارت `RTX 3060 6GB` أو أي كارت NVIDIA على Windows).

> **ملاحظة مهمة:** جميع مسارات الكود داخل مجلد `src/` مكتوبة كـ **Relative Paths**، لذلك سيعمل المشروع من أي مكان تفك فيه الضغط بدون تعديل أي مسار.

---

## الحالة 1: لو عايز تفتح الـ Notebook وتشوف النتائج أو تعرضها يوم المناقشة فوراً
* الموديلات المدربة محفوظة بالفعل داخل `models/`.
* الرسومات والنتائج محفوظة داخل `outputs/` وموجودة داخل الـ Notebook (`src/Rice_Classification_Project.ipynb`).
* فقط افتح العرض التقديمي أو الـ Notebook في VS Code / Jupyter.

---

## الحالة 2: لو عايز تشغل الكود والتدريب على كارت الـ GPU عندك (مرة واحدة فقط - 5 دقائق)

### 1. تأكد من وجود Miniconda3
لو مش متثبت عندك، نزّله وثبّته:
```powershell
curl.exe -L -o "$env:TEMP\miniconda3.exe" "https://repo.anaconda.com/miniconda/Miniconda3-latest-Windows-x86_64.exe"
Start-Process -FilePath "$env:TEMP\miniconda3.exe" -ArgumentList "/InstallationType=JustMe", "/RegisterPython=0", "/AddToPath=0", "/S", "/D=$env:USERPROFILE\miniconda3" -Wait
```

### 2. أنشئ البيئة المعزولة `ds_project` من ملف `environment.yml`
افتح PowerShell جوه مجلد `DS_Project` وشغّل:
```powershell
& "$env:USERPROFILE\miniconda3\Scripts\conda.exe" env create -f environment.yml
```
*(أو يدوياً:)*
```powershell
& "$env:USERPROFILE\miniconda3\Scripts\conda.exe" create -n ds_project -c conda-forge --override-channels -y python=3.10 cudatoolkit=11.2 cudnn=8.1.0
& "$env:USERPROFILE\miniconda3\envs\ds_project\Scripts\pip.exe" install "tensorflow==2.10.1" "numpy<2" scikit-learn matplotlib seaborn pandas pillow jupyter ipykernel python-pptx
```

### 3. سجّل الـ Kernel في Jupyter وتأكد إن الـ GPU شغال
```powershell
$envPath = "$env:USERPROFILE\miniconda3\envs\ds_project"
$env:PATH = "$envPath;$envPath\Library\bin;$envPath\Scripts;$env:PATH"
& "$envPath\python.exe" -m ipykernel install --user --name ds_project --display-name "Python (ds_project GPU)"
& "$envPath\python.exe" -c "import tensorflow as tf; print('TF:', tf.__version__, 'GPUs:', tf.config.list_physical_devices('GPU'))"
```
لو طبعلك `GPUs: [PhysicalDevice(name='/physical_device:GPU:0', device_type='GPU')]` كده جهازك جاهز 100%!

---

## طريقة التشغيل (اختار حالة من الاتنين)

> **ملاحظة مهمة قبل التشغيل في PowerShell:**
> السطرين الأولانيين (`$envPath` و `$env:PATH`) بيوصلوا نافذة PowerShell الحالية ببيئة `ds_project` وملفات كارت الشاشة (`Library\bin`) — بيتكتبوا **مرة واحدة فقط** في كل نافذة PowerShell تفتحها.
> لو عاوز تشغّل من **VS Code** مباشرةً بعد كده بدون ما تكتبهم، نفّذ الأمر ده **مرة واحدة فقط**:
> ```powershell
> & "$env:USERPROFILE\miniconda3\Scripts\conda.exe" init powershell
> ```
> وبعدها اقفل VS Code وافتحه تاني، واختار `ds_project` من تحت على اليمين (لملفات `.py`) أو `Python (ds_project GPU)` من فوق على اليمين (للنوتبوك).

---

### الخيار (أ): تشغيل سريع — Load للموديلات والنتائج السابقة (10 ثواني)
استخدمه لو عاوز تفتح النوتبوك وتشوف التقييم والرسومات فوراً من غير ما تعيد التدريب:
```powershell
$envPath = "$env:USERPROFILE\miniconda3\envs\ds_project"
$env:PATH = "$envPath;$envPath\Library\bin;$envPath\Scripts;$env:PATH"

& "$envPath\python.exe" -m jupyter notebook src\Rice_Classification_Project.ipynb
```
*(أو افتح `src\Rice_Classification_Project.ipynb` جوه VS Code واختار Kernel: `Python (ds_project GPU)` ودوس Run All).*

---

### الخيار (ب): إعادة التدريب من الصفر — Train from Scratch (~6 إلى 7 دقائق)
استخدمه لو عاوز تدرب الموديلات الـ 4 من البداية على كارت الشاشة عندك (هيعيد حفظ الموديلات في `models/` والرسومات في `outputs/` تلقائياً):
```powershell
$envPath = "$env:USERPROFILE\miniconda3\envs\ds_project"
$env:PATH = "$envPath;$envPath\Library\bin;$envPath\Scripts;$env:PATH"

& "$envPath\python.exe" src\01_eda_and_split.py
& "$envPath\python.exe" src\02_train_from_scratch.py
& "$envPath\python.exe" src\03_train_pretrained.py
& "$envPath\python.exe" src\04_evaluate_and_compare.py
```
