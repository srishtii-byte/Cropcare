<div align="center">

# 🌱 CropCare AI

**AI-powered crop leaf disease detection with a beautiful dark-themed frontend**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15%2B-FF6F00?logo=tensorflow&logoColor=white)](https://tensorflow.org)
[![Flask](https://img.shields.io/badge/Flask-3.0%2B-000000?logo=flask&logoColor=white)](https://flask.palletsprojects.com)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

> *Give your crops a healthier future — snap a leaf, get an AI diagnosis.*

</div>

---

## 📖 Overview

CropCare AI is a full-stack crop disease detection system built for farmers and agronomists. Upload a photo of a crop leaf through the elegant web interface, and the system uses a trained MobileNetV2 Keras model to identify **38 plant disease classes** across 14 crops. Results include a confidence score, care guidance in **English or Hindi**, and an optional voice readout.

---

## ✨ Features

| Feature | Details |
|---|---|
| 🤖 AI Diagnosis | MobileNetV2 Keras model, 38 disease/healthy classes |
| 🖼️ Image Upload | Drag-and-drop or file picker; JPG, PNG, WebP up to 10 MB |
| 🌐 Bilingual | Full English ↔ Hindi UI and care guidance |
| 🎙️ Voice Assistant | Speech recognition commands + text-to-speech readout |
| 📊 Confidence Score | Live confidence bar + top-3 alternative predictions |
| 💊 Action Plan | Symptoms, suggested treatment, and prevention per disease |
| 📜 Scan History | Last 20 scans stored in browser `localStorage` |
| 📱 Responsive | Works on desktop and mobile browsers |

---

## 🗂️ Project Structure

```
Cropcare/
├── frontend/                # Static HTML/CSS/JS web app
│   ├── index.html           # Main page — full dark-green UI
│   ├── style.css            # Design system (CSS variables, glassmorphism)
│   └── script.js            # API client, voice assistant, scan history
│
└── model/                   # Backend + ML model
    ├── flask_app.py          # ✅ Flask REST API (connects frontend ↔ model)
    ├── app.py               # Streamlit prototype (standalone, independent)
    ├── crop_model.keras      # Trained MobileNetV2 Keras model
    ├── remedy.mp3            # Sample audio output
    └── requirements.txt      # Python dependencies
```

---

## 🚀 Quick Start

### 1 — Clone the repository

```bash
git clone https://github.com/srishtii-byte/Cropcare.git
cd Cropcare
```

### 2 — Set up Python environment

```bash
cd model
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3 — Install dependencies

```bash
pip install -r requirements.txt
```

### 4 — Start the Flask backend

```bash
python flask_app.py
```

The API will start at **`http://127.0.0.1:5000`**.  
You should see: `Model loaded. Output classes: 38`

### 5 — Open the frontend

Open `frontend/index.html` directly in your browser — it connects automatically to the Flask backend at `http://127.0.0.1:5000`.

> **Tip:** The status indicator in the top-right navbar turns **green** when the model is connected. If it shows red, make sure `flask_app.py` is running.

---

## 🌐 API Reference

All endpoints are served by `flask_app.py`.

### `GET /api/health`

Check whether the backend and model are running.

**Response (200)**
```json
{
  "status": "ok",
  "model_ready": true,
  "classes": 38,
  "message": "Model is loaded and ready."
}
```

---

### `POST /api/predict`

Upload a leaf image and receive predictions.

**Request** — `multipart/form-data`

| Field | Type | Description |
|---|---|---|
| `image` | file | Leaf image (JPG, PNG, WebP) |
| `language` | string | `"en"` or `"hi"` (optional, default `"en"`) |

**Response (200)**
```json
{
  "success": true,
  "predicted_class": "Tomato___Early_blight",
  "confidence": 0.934,
  "predictions": [
    { "class_name": "Tomato___Early_blight", "confidence": 0.934 },
    { "class_name": "Tomato___Late_blight",  "confidence": 0.041 },
    { "class_name": "Tomato___Target_Spot",  "confidence": 0.012 }
  ],
  "guidance": {
    "disease": "Tomato Early Blight",
    "type": "Fungal Disease",
    "cause": "Alternaria solani",
    "symptoms": ["Dark concentric ring lesions on older leaves", "..."],
    "treatment": ["Apply chlorothalonil or mancozeb fungicide", "..."],
    "prevention": ["Mulch soil to reduce splash", "..."]
  },
  "disclaimer": "CropCare AI is an experimental tool..."
}
```

---

### `POST /api/guidance`

Retrieve guidance for a known class (used when switching language).

**Request** — `application/json`
```json
{
  "predicted_class": "Potato___Late_blight",
  "confidence": 0.87,
  "language": "hi"
}
```

**Response (200)**
```json
{
  "success": true,
  "guidance": { "disease": "आलू पछेती झुलसा", ... },
  "disclaimer": "CropCare AI एक प्रायोगिक उपकरण है..."
}
```

---

## 🌿 Supported Crops & Diseases

| Crop | Disease Classes |
|---|---|
| **Apple** | Apple Scab, Black Rot, Cedar Apple Rust, Healthy |
| **Blueberry** | Healthy |
| **Cherry** | Powdery Mildew, Healthy |
| **Corn (Maize)** | Gray Leaf Spot, Common Rust, Northern Leaf Blight, Healthy |
| **Grape** | Black Rot, Esca (Black Measles), Leaf Blight, Healthy |
| **Orange** | Citrus Greening (HLB) |
| **Peach** | Bacterial Spot, Healthy |
| **Bell Pepper** | Bacterial Spot, Healthy |
| **Potato** | Early Blight, Late Blight, Healthy |
| **Raspberry** | Healthy |
| **Soybean** | Healthy |
| **Squash** | Powdery Mildew |
| **Strawberry** | Leaf Scorch, Healthy |
| **Tomato** | Bacterial Spot, Early Blight, Late Blight, Leaf Mold, Septoria Leaf Spot, Spider Mites, Target Spot, Yellow Leaf Curl Virus, Mosaic Virus, Healthy |

---

## 🎙️ Voice Commands

The built-in voice assistant supports the following spoken commands:

| Command | Action |
|---|---|
| `"scan"` / `"analyze"` / `"जांच"` / `"स्कैन"` | Start leaf analysis |
| `"read report"` / `"speak result"` / `"परिणाम"` | Read AI diagnosis aloud |
| `"history"` / `"इतिहास"` | Scroll to scan history |
| `"reset"` / `"clear image"` / `"रीसेट"` | Remove selected image |
| `"hindi"` / `"हिंदी"` | Switch UI to Hindi |
| `"english"` / `"अंग्रेज़ी"` | Switch UI to English |

> Voice commands work in **Chrome** and **Edge** (Web Speech API).

---

## ⚙️ Configuration

The frontend target URL is set at the top of `frontend/script.js`:

```js
const BACKEND_URL = "http://127.0.0.1:5000";
```

Change this to your deployed server address if hosting remotely (e.g., `https://your-api.onrender.com`).

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| **ML Model** | TensorFlow / Keras — MobileNetV2, trained on PlantVillage dataset |
| **Backend** | Python 3.10+, Flask 3, Flask-CORS, Pillow, NumPy |
| **Frontend** | Vanilla HTML5, CSS3, JavaScript (ES2022) |
| **Fonts** | DM Sans + Space Grotesk (Google Fonts) |
| **Voice** | Web Speech API (SpeechRecognition + SpeechSynthesis) |
| **Storage** | Browser `localStorage` for scan history |

---

## ⚠️ Important Notes

> [!IMPORTANT]
> **CropCare AI is an experimental tool.** Results are based on image pattern matching and are **not** a substitute for professional agronomic advice. Always confirm uncertain diagnoses with a local agricultural expert before applying any treatment.

> [!NOTE]
> The model was trained on the **PlantVillage** dataset and performs best on clear, well-lit, single-leaf photos against a plain background.

> [!TIP]
> For best results: use a focused photo, ensure good lighting, show a single visible leaf, and avoid blurry or heavily shadowed images.

---

## 🤝 Contributing

Pull requests are welcome! For major changes, please open an issue first to discuss what you would like to change.

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).

---

<div align="center">
Made with 🌱 by <a href="https://github.com/srishtii-byte">srishtii-byte,Adibanocode,shrooty</a> · AgriTech Hackathon Project
</div>
