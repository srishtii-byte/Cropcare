import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np
from gtts import gTTS
import time

# 1. PAGE CONFIG
st.set_page_config(page_title="Crop Doctor AI", page_icon="🌱", layout="wide")

# 2. ADVANCED CUSTOM CSS (Professional & Cute)
st.markdown("""
    <style>
    /* Import a cute, rounded font */
    @import url('https://fonts.googleapis.com/css2?family=Nunito:wght@400;600;700;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Nunito', sans-serif;
    }
    
    /* Soft pastel background */
    .stApp {
        background-color: #f8fafc;
        background-image: radial-gradient(#dcfce7 1px, transparent 1px);
        background-size: 20px 20px;
    }
    
    /* Gradient Title */
    h1 {
        background: -webkit-linear-gradient(45deg, #166534, #22c55e);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
        text-align: center;
        padding-bottom: 10px;
    }
    
    .subtitle {
        text-align: center;
        color: #475569;
        font-size: 1.2rem;
        margin-bottom: 2rem;
        font-weight: 600;
    }

    /* Cute floating animation for the header */
    .floating-plant {
        text-align: center;
        font-size: 4rem;
        animation: float 3s ease-in-out infinite;
        margin-bottom: -20px;
    }
    @keyframes float {
        0% { transform: translateY(0px); }
        50% { transform: translateY(-15px); }
        100% { transform: translateY(0px); }
    }

    /* Style the File Uploader to look like a cute dropzone */
    [data-testid="stFileUploadDropzone"] {
        border: 2px dashed #22c55e;
        border-radius: 20px;
        background-color: #f0fdf4;
        transition: all 0.3s ease;
    }
    [data-testid="stFileUploadDropzone"]:hover {
        border-color: #16a34a;
        background-color: #dcfce7;
        transform: scale(1.02);
    }

    /* Professional Result Card with rounded corners */
    .result-card {
        background-color: white;
        padding: 30px;
        border-radius: 24px;
        box-shadow: 0 10px 25px rgba(0,0,0,0.05);
        border: 1px solid #e2e8f0;
        border-top: 8px solid #22c55e;
        margin-bottom: 20px;
        text-align: center;
    }
    .diagnosis-text {
        font-size: 1.8rem;
        font-weight: 800;
        color: #166534;
        margin: 10px 0;
    }
    .confidence-text {
        font-size: 1.1rem;
        color: #64748b;
        font-weight: 600;
    }
    .confidence-score {
        font-size: 2.5rem;
        font-weight: 800;
        color: #22c55e;
        margin: 0;
    }

    /* Warning Card */
    .warning-card {
        background-color: #fffbeb;
        padding: 25px;
        border-radius: 20px;
        border: 1px solid #fde68a;
        border-left: 8px solid #f59e0b;
        color: #92400e;
        box-shadow: 0 4px 6px rgba(0,0,0,0.05);
    }

    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background-color: #f0fdf4;
        border-right: 2px solid #dcfce7;
    }
    
    /* Custom Audio Player */
    audio {
        width: 100%;
        border-radius: 30px;
        outline: none;
    }
    </style>
""", unsafe_allow_html=True)

# --- SIDEBAR ---
with st.sidebar:
    st.markdown('<div style="text-align: center; font-size: 3rem;">🌿</div>', unsafe_allow_html=True)
    st.markdown("<h2 style='text-align: center; color: #166534;'>Crop Doctor</h2>", unsafe_allow_html=True)
    
    # Language Toggle
    st.markdown("### 🌐 Language / भाषा")
    lang_choice = st.radio("", ["English 🇬🇧", "हिंदी 🇮🇳"], horizontal=True, label_visibility="collapsed")
    is_hindi = "हिंदी" in lang_choice
    
    st.divider()
    
    st.info("**Engine:** MobileNetV2\n\n**Classes:** 38\n\n**Accuracy:** 80.55%\n\n**Track:** AgriTech")
    st.divider()
    
    if "history" not in st.session_state:
        st.session_state.history = []
        
    st.subheader("📜 Recent Scans" if not is_hindi else "📜 हाल के स्कैन")
    if len(st.session_state.history) == 0:
        st.write("No recent scans." if not is_hindi else "कोई हालिया स्कैन नहीं।")
    else:
        for item in reversed(st.session_state.history[-4:]): # Show last 4
            st.markdown(f"<div style='background: white; padding: 10px; border-radius: 10px; margin-bottom: 5px; font-size: 0.9rem; box-shadow: 0 2px 4px rgba(0,0,0,0.05);'>✅ {item}</div>", unsafe_allow_html=True)

# --- MAIN UI DICTIONARIES ---
if is_hindi:
    ui = {
        "title": "क्रॉप डॉक्टर AI",
        "subtitle": "किसानों को तुरंत AI रोग निदान के साथ सशक्त बनाना।",
        "upload_heading": "📸 छवि अपलोड करें",
        "results_heading": "📊 निदान परिणाम",
        "detected_disease": "पहचानी गई बीमारी:",
        "confidence": "आत्मविश्वास स्कोर:",
        "recommended_action": "💊 अनुशंसित कार्रवाई:",
        "audio_label": "🔊 हिंदी में उपचार सुनें",
        "warning_title": "⚠️ कम आत्मविश्वास चेतावनी",
        "warning_text": "AI केवल {conf:.2f}% आश्वस्त है। फसल को नुकसान से बचाने के लिए, कृपया स्थानीय कृषि विशेषज्ञ से सलाह लें।",
        "analyzing": "🧠 पत्ती का विश्लेषण किया जा रहा है...",
        "no_remedy": "कोई विशिष्ट उपचार नहीं मिला। कृपया विशेषज्ञ से सलाह लें।"
    }
else:
    ui = {
        "title": "Crop Doctor AI",
        "subtitle": "Empowering farmers with instant AI disease diagnosis.",
        "upload_heading": "📸 Upload Image",
        "results_heading": "📊 Diagnosis Results",
        "detected_disease": "Detected Disease:",
        "confidence": "Confidence Score:",
        "recommended_action": "💊 Recommended Action:",
        "audio_label": "🔊 Listen to Remedy in Hindi",
        "warning_title": "⚠️ Low Confidence Warning",
        "warning_text": "The AI is only {conf:.2f}% confident. To prevent crop damage, we highly recommend consulting a local agricultural expert.",
        "analyzing": "🧠 Analyzing leaf...",
        "no_remedy": "No specific remedy found. Please consult an expert."
    }

# --- MAIN APP UI START ---
st.markdown('<div class="floating-plant">🌱</div>', unsafe_allow_html=True)
st.title(ui["title"])
st.markdown(f'<p class="subtitle">{ui["subtitle"]}</p>', unsafe_allow_html=True)

@st.cache_resource
def load_model():
    return tf.keras.models.load_model('crop_model.keras')

try:
    model = load_model()
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

remedies_en = {
    "Tomato___Healthy": "Your plant is healthy! Keep up the good work.",
    "Tomato___Early_blight": "Apply fungicide containing chlorothalonil. Remove infected leaves.",
    "Tomato___Late_blight": "Remove and destroy infected plants immediately. Use copper-based fungicide.",
    "Potato___Healthy": "Healthy plant. Ensure proper watering.",
    "Potato___Early_blight": "Apply fungicide, ensure crop rotation.",
    "Corn_(maize)___Common_rust_": "Apply fungicide if infection is severe. Plant resistant varieties next season.",
    "Cherry_(including_sour)___Powdery_mildew": "Apply sulfur-based fungicide. Ensure good air circulation around the tree.",
    "Apple___Apple_scab": "Apply fungicide early in the season. Rake and destroy fallen leaves.",
    "Grape___Black_rot": "Remove infected leaves. Apply fungicide. Prune for better airflow."
}

remedies_hi = {
    "Tomato___Healthy": "आपका पौधा स्वस्थ है! पानी देते रहें।",
    "Tomato___Early_blight": "कवकनाशी का छिड़काव करें और संक्रमित पत्तियों को हटा दें।",
    "Tomato___Late_blight": "संक्रमित पौधों को तुरंत नष्ट करें और तांबा आधारित कवकनाशी का उपयोग करें।",
    "Potato___Healthy": "पौधा स्वस्थ है। उचित सिंचाई सुनिश्चित करें।",
    "Potato___Early_blight": "कवकनाशी का छिड़काव करें और फसल चक्र अपनाएं।",
    "Corn_(maize)___Common_rust_": "यदि संक्रमण गंभीर है तो कवकनाशी लगाएं।",
    "Cherry_(including_sour)___Powdery_mildew": "सल्फर आधारित कवकनाशी लगाएं और पेड़ के चारों ओर हवा का संचार अच्छा रखें।",
    "Apple___Apple_scab": "शुरुआती मौसम में कवकनाशी लगाएं। गिरी हुई पत्तियों को इकट्ठा करके नष्ट करें।",
    "Grape___Black_rot": "संक्रमित पत्तियों को हटा दें। कवकनाशी लगाएं। बेहतर हवा के लिए छंटाई करें।"
}

class_names = ['Apple___Apple_scab', 'Apple___Black_rot', 'Apple___Cedar_apple_rust', 'Apple___healthy', 'Blueberry___healthy', 'Cherry_(including_sour)___Powdery_mildew', 'Cherry_(including_sour)___healthy', 'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot', 'Corn_(maize)___Common_rust_', 'Corn_(maize)___Northern_Leaf_Blight', 'Corn_(maize)___healthy', 'Grape___Black_rot', 'Grape___Esca_(Black_Measles)', 'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)', 'Grape___healthy', 'Orange___Haunglongbing_(Citrus_greening)', 'Peach___Bacterial_spot', 'Peach___healthy', 'Pepper,_bell___Bacterial_spot', 'Pepper,_bell___healthy', 'Potato___Early_blight', 'Potato___Late_blight', 'Potato___healthy', 'Raspberry___healthy', 'Soybean___healthy', 'Squash___Powdery_mildew', 'Strawberry___Leaf_scorch', 'Strawberry___healthy', 'Tomato___Bacterial_spot', 'Tomato___Early_blight', 'Tomato___Late_blight', 'Tomato___Leaf_Mold', 'Tomato___Septoria_leaf_spot', 'Tomato___Spider_mites Two-spotted_spider_mite', 'Tomato___Target_Spot', 'Tomato___Tomato_Yellow_Leaf_Curl_Virus', 'Tomato___Tomato_mosaic_virus', 'Tomato___healthy']

class_names_hi_map = {
    'Apple___Apple_scab': 'सेब - एप्पल स्कैब', 'Apple___Black_rot': 'सेब - ब्लैक रॉट', 'Apple___Cedar_apple_rust': 'सेब - सीडर एप्पल रस्ट', 'Apple___healthy': 'सेब - स्वस्थ', 'Blueberry___healthy': 'ब्लूबेरी - स्वस्थ', 'Cherry_(including_sour)___Powdery_mildew': 'चेरी - पाउडरी मिल्ड्यू', 'Cherry_(including_sour)___healthy': 'चेरी - स्वस्थ', 'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot': 'मक्का - ग्रे लीफ स्पॉट', 'Corn_(maize)___Common_rust_': 'मक्का - कॉमन रस्ट', 'Corn_(maize)___Northern_Leaf_Blight': 'मक्का - नॉर्दर्न लीफ ब्लाइट', 'Corn_(maize)___healthy': 'मक्का - स्वस्थ', 'Grape___Black_rot': 'अंगूर - ब्लैक रॉट', 'Grape___Esca_(Black_Measles)': 'अंगूर - एस्का (ब्लैक मीसल्स)', 'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)': 'अंगूर - लीफ ब्लाइट', 'Grape___healthy': 'अंगूर - स्वस्थ', 'Orange___Haunglongbing_(Citrus_greening)': 'संतरा - सिट्रस ग्रीनिंग', 'Peach___Bacterial_spot': 'आड़ू - बैक्टीरियल स्पॉट', 'Peach___healthy': 'आड़ू - स्वस्थ', 'Pepper,_bell___Bacterial_spot': 'शिमला मिर्च - बैक्टीरियल स्पॉट', 'Pepper,_bell___healthy': 'शिमला मिर्च - स्वस्थ', 'Potato___Early_blight': 'आलू - अगेती झुलसा', 'Potato___Late_blight': 'आलू - पछेती झुलसा', 'Potato___healthy': 'आलू - स्वस्थ', 'Raspberry___healthy': 'रास्पबेरी - स्वस्थ', 'Soybean___healthy': 'सोयाबीन - स्वस्थ', 'Squash___Powdery_mildew': 'स्क्वैश - पाउडरी मिल्ड्यू', 'Strawberry___Leaf_scorch': 'स्ट्रॉबेरी - लीफ स्कॉर्च', 'Strawberry___healthy': 'स्ट्रॉबेरी - स्वस्थ', 'Tomato___Bacterial_spot': 'टमाटर - बैक्टीरियल स्पॉट', 'Tomato___Early_blight': 'टमाटर - अगेती झुलसा', 'Tomato___Late_blight': 'टमाटर - पछेती झुलसा', 'Tomato___Leaf_Mold': 'टमाटर - लीफ मोल्ड', 'Tomato___Septoria_leaf_spot': 'टमाटर - सेप्टोरिया लीफ स्पॉट', 'Tomato___Spider_mites Two-spotted_spider_mite': 'टमाटर - स्पाइडर माइट्स', 'Tomato___Target_Spot': 'टमाटर - टारगेट स्पॉट', 'Tomato___Tomato_Yellow_Leaf_Curl_Virus': 'टमाटर - येलो लीफ कर्ल वायरस', 'Tomato___Tomato_mosaic_virus': 'टमाटर - मोज़ेक वायरस', 'Tomato___healthy': 'टमाटर - स्वस्थ'
}

col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.markdown(f"<h3 style='text-align: center; color: #475569;'>{ui['upload_heading']}</h3>", unsafe_allow_html=True)
    uploaded_file = st.file_uploader("", type=["jpg", "jpeg", "png"])
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.markdown('<div style="border-radius: 20px; overflow: hidden; box-shadow: 0 10px 20px rgba(0,0,0,0.1);">', unsafe_allow_html=True)
        st.image(image, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

with col2:
    if uploaded_file is not None:
        with st.spinner(ui["analyzing"]):
            time.sleep(0.5) 
            
            img = image.resize((224, 224))
            img_array = np.array(img)
            img_array = np.expand_dims(img_array, axis=0)
            
            predictions = model.predict(img_array)
            predicted_class_index = np.argmax(predictions[0])
            confidence = np.max(predictions[0]) * 100
            
            raw_class = class_names[predicted_class_index]
            display_disease = class_names_hi_map.get(raw_class, raw_class.replace('___', ' - ')) if is_hindi else raw_class.replace('___', ' - ')
            
            st.markdown(f"<h3 style='text-align: center; color: #475569;'>{ui['results_heading']}</h3>", unsafe_allow_html=True)
            
            if confidence < 65:
                st.markdown(f"""
                <div class="warning-card">
                    <h4>{ui['warning_title']}</h4>
                    <p>{ui['warning_text'].format(conf=confidence)}</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.balloons()
                
                if display_disease not in st.session_state.history:
                    st.session_state.history.append(display_disease)
                
                st.markdown(f"""
                <div class="result-card">
                    <p class="confidence-text">{ui['detected_disease']}</p>
                    <p class="diagnosis-text">{display_disease}</p>
                    <p class="confidence-text" style="margin-top: 20px;">{ui['confidence']}</p>
                    <p class="confidence-score">{confidence:.2f}%</p>
                </div>
                """, unsafe_allow_html=True)
                
                st.progress(int(confidence))
                
                remedy = remedies_hi.get(raw_class, ui["no_remedy"]) if is_hindi else remedies_en.get(raw_class, ui["no_remedy"])
                audio_text = remedies_hi.get(raw_class, "कृपया किसी कृषि विशेषज्ञ से सलाह लें।")
                
                st.info(f"**{ui['recommended_action']}** {remedy}")
                
                with st.expander(ui['audio_label'], expanded=True):
                    try:
                        tts = gTTS(text=audio_text, lang='hi')
                        tts.save("remedy.mp3")
                        audio_file = open("remedy.mp3", "rb")
                        st.audio(audio_file.read(), format="mp3")
                    except Exception:
                        st.write("Audio generation failed.")