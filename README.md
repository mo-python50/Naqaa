<h1 align="center">🎙️ Naqaa · نقاء التلاوة</h1>

<p align="center">
  <strong>تنظيف تسجيلات المحافل القديمة: حذف أصوات الحضور وتوحيد السكتات بين الآيات</strong><br />
  Clean old live Quran recitation recordings: remove audience sounds and even out the pauses
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.12-183f5b?style=flat-square&logo=python&logoColor=white" />
  <img alt="Audio" src="https://img.shields.io/badge/Audio-ffmpeg-0f795e?style=flat-square" />
  <img alt="Voice print" src="https://img.shields.io/badge/AI-Voice%20print-285f87?style=flat-square" />
  <img alt="Viterbi" src="https://img.shields.io/badge/Decision-Viterbi-ba7517?style=flat-square" />
  <img alt="Rule" src="https://img.shields.io/badge/Rule-When%20in%20doubt%2C%20keep-10211c?style=flat-square" />
</p>

<p align="center"><a href="#العربية">العربية</a> · <a href="#english">English</a></p>

---

<a id="العربية"></a>

## المشروع في سطر واحد

برنامج بلغة Python ياخذ تسجيل تلاوة من محفل قديم، ويحذف أصوات الحضور («الله»، «ربنا يبارك فيك»)، ويخلي كل سكتة بين الآيات بالمدة اللي تختارها، **بدون ما يقطع ولا حرف من القارئ**.

## شرح بالفيديو

▶️ [شاهد شرح المشروع على يوتيوب](https://youtube.com/PUT-LINK-HERE)

## المشكلة

| المشكلة | مثال |
|---|---|
| **أصوات الحضور** | آخر كل آية يصيح اللي حول القارئ |
| **سكتات عشوائية** | مرة ثانية ومرة دقيقتين بين الآيات |

والقاعدة اللي ما نتنازل عنها: **عند الشك، نبقي.**

## طريقتين في نفس المشروع

| الطريقة | كيف تشتغل؟ | تختارها من |
|---|---|---|
| **classic** (طريقتنا الأولى) | تقيس قوة الصوت عشان تلقى التلاوة، وبعدين بصمة الصوت (Resemblyzer + ECAPA) تكشف المقاطع اللي ما تشبه القارئ. | `METHOD = "classic"` |
| **classic2** (الطريقة الثانية) | ثلاث مجسات (بصمة الصوت، نوع الصوت، النغمة)، ومصنّف صغير يتعلم من كل مقطع لحاله، وقرار ثابت ما يتقلب (Viterbi)، وحماية لأطراف الآيات. | `METHOD = "classic2"` |

## طريقة التشغيل

تحتاج **Python 3.12**.

```bash
git clone https://github.com/mo-python50/Naqaa.git
cd Naqaa
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install resemblyzer --no-deps
```

بعدها افتح `settings.py` وحط اسم المقطع ومدة السكتة:

```python
INPUT_FILE = "sample.mp3"
PAUSE_SECONDS = 1.0
METHOD = "classic2"
```

وشغّل:

```bash
python run.py
```

الناتج يطلع جنب المقطع الأصلي باسم `..._final.mp3`.

في المجلد ثلاث مقاطع للتجربة (`sample.mp3` و `sample2.mp3` و `sample3.mp3`) ونتائجها النهائية (`..._final.mp3`)، تقدر تسمعها قبل وبعد.

## النتائج

| المقطع | قبل | بعد |
|---|---:|---:|
| sample (classic2) | 7:01 | 1:44 |
| sample3 (classic2) | 0:45 | 0:18 |
| sample (classic) | 7:01 | 2:25 |

- طريقة classic2 حذفت **كل** مواضع الحضور اللي سمعناها في المقطع الأول.
- كل النماذج داخل البرنامج: **25 ميغا** بدون تنزيل.
- تسجيل طوله **56 دقيقة** خلص في **6 دقائق** على جهاز عادي.

## وش تعلمنا؟

- **ابدأ صغير.** أول خطة كانت 37 مهمة، اختصرناها لـ 12.
- **جرّب قبل ما تثق بأي أداة.** نموذج Silero لقط 13 ثانية بس من التلاوة، لأنه يحسبها غناء.
- **حلّل نسخة وقص من الأصل.** شلنا الخشخشة من نسخة التحليل بس، وصار الفرق بين التلاوة والسكتة 31 ديسيبل بدل 14.
- **لا تضبط الأرقام على مقطع واحد.** لما جربنا مقطع ثاني صار يقطع وسط التلاوة، وهذا اللي ودّانا للطريقة الثانية.

## ملفات المشروع

| الملف | وظيفته |
|---|---|
| `settings.py` | الإعدادات: المقطع، السكتة، الطريقة |
| `run.py` | التشغيل |
| `experiments.py` | تجارب: قوة الصوت، ومقارنة Resemblyzer و ECAPA |
| `naqaa/audio.py` | كل شغل ffmpeg: قراءة الصوت وحفظه، وبناء الناتج |
| `naqaa/detect.py` | النماذج والتحليل وقرار Viterbi |
| `naqaa/clean.py` | الطريقتين: classic2 و classic |
| `naqaa/models/` | نماذج classic2 (ONNX) |
| `Basi.py` ... `listen.py` | ملفات التعلّم الأولى، خطوة بخطوة |

---

<a id="english"></a>

## English

### What is this?

A Python tool for old live Quran recitation recordings. It removes audience sounds and sets every pause between verses to the length you choose. **It never cuts the reciter.**

### Video

▶️ [Watch the project walkthrough on YouTube](https://youtube.com/PUT-LINK-HERE)

### The rule

**When in doubt, keep.**

### Two methods

| Method | How it works | Set with |
|---|---|---|
| **classic** | Finds the recitation by loudness, then voice prints (Resemblyzer + ECAPA) flag parts that do not sound like the reciter. | `METHOD = "classic"` |
| **classic2** | Three sensors (voice print, sound type, pitch), a small classifier trained on each file, a steady decision (Viterbi), and protection for verse edges. | `METHOD = "classic2"` |

### How to run

You need **Python 3.12**.

```bash
git clone https://github.com/mo-python50/Naqaa.git
cd Naqaa
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install resemblyzer --no-deps
```

Set the file and pause in `settings.py`, then run:

```bash
python run.py
```

The result is saved next to the input as `..._final.mp3`.

Three test clips (`sample.mp3`, `sample2.mp3`, `sample3.mp3`) and their results (`..._final.mp3`) are included, so you can hear before and after.

### Results

| File | Before | After |
|---|---:|---:|
| sample (classic2) | 7:01 | 1:44 |
| sample3 (classic2) | 0:45 | 0:18 |
| sample (classic) | 7:01 | 2:25 |

- The classic2 method removed **every** audience spot we heard in the first file.
- All models are inside the project: **25 MB**, no downloads.
- A **56-minute** recording takes about **6 minutes** on a normal PC.

### What we learned

- **Start small.** The first plan had 37 tasks. We cut it to 12.
- **Test a tool before you trust it.** Silero caught only 13 seconds of recitation.
- **Analyze a copy, cut the original.** Removing hiss from the analysis copy raised the gap from 14 dB to 31 dB.
- **Do not tune on one file.** Numbers tuned on one clip cut the reciter on another.

### Project files

```text
settings.py         Settings: file, pause, method
run.py              Run
experiments.py      Loudness test and model comparison
naqaa/audio.py      All ffmpeg work: read, save, build the output
naqaa/detect.py     Models, analysis and the Viterbi decision
naqaa/clean.py      Both methods: classic2 and classic
naqaa/models/       classic2 models (ONNX)
Basi.py ... listen.py   First learning files, step by step
```

### Credits

| Model | Source | License |
|---|---|---|
| Speaker encoder | [Resemblyzer](https://github.com/resemble-ai/Resemblyzer) | Apache-2.0 |
| Sound type tagger | [EfficientAT](https://github.com/fschmid56/EfficientAT) | MIT |
| ECAPA | [SpeechBrain](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb) | Apache-2.0 |
| AudioSet labels | Google AudioSet | CC BY 4.0 |

---

<p align="center">Learning project · مشروع تعلّم</p>
