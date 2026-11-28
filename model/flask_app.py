"""
CropCare AI — Flask REST Backend
Connects the HTML/CSS/JS frontend to the trained Keras model.

Endpoints:
  GET  /api/health   → model readiness + class count
  POST /api/predict  → image → top predictions + guidance
  POST /api/guidance → class name + language → guidance block
"""

import os
import io
import logging
import traceback

import numpy as np
from PIL import Image
from flask import Flask, jsonify, request
from flask_cors import CORS

# ---------------------------------------------------------------------------
# Lazy-load TensorFlow so the app starts faster if TF is slow to import
# ---------------------------------------------------------------------------
_model = None
_model_load_error = None

CLASS_NAMES = [
    "Apple___Apple_scab",
    "Apple___Black_rot",
    "Apple___Cedar_apple_rust",
    "Apple___healthy",
    "Blueberry___healthy",
    "Cherry_(including_sour)___Powdery_mildew",
    "Cherry_(including_sour)___healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight",
    "Corn_(maize)___healthy",
    "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "Grape___healthy",
    "Orange___Haunglongbing_(Citrus_greening)",
    "Peach___Bacterial_spot",
    "Peach___healthy",
    "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Raspberry___healthy",
    "Soybean___healthy",
    "Squash___Powdery_mildew",
    "Strawberry___Leaf_scorch",
    "Strawberry___healthy",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
]

# ---------------------------------------------------------------------------
# Guidance database — English
# Each entry: disease, type, cause, symptoms, treatment, prevention
# ---------------------------------------------------------------------------
GUIDANCE_EN = {
    "Apple___Apple_scab": {
        "disease": "Apple Scab",
        "type": "Fungal Disease",
        "cause": "Venturia inaequalis fungus",
        "symptoms": [
            "Olive-green or brown scabby spots on leaves",
            "Leaves may curl and fall early",
            "Dark rough lesions on fruit surface",
        ],
        "treatment": [
            "Apply fungicide (e.g., captan or mancozeb) early in spring",
            "Remove and destroy infected fallen leaves",
            "Avoid overhead irrigation",
        ],
        "prevention": [
            "Plant scab-resistant apple varieties",
            "Prune trees to improve air circulation",
            "Rake and dispose of fallen leaves in autumn",
        ],
    },
    "Apple___Black_rot": {
        "disease": "Apple Black Rot",
        "type": "Fungal Disease",
        "cause": "Botryosphaeria obtusa fungus",
        "symptoms": [
            "Circular brown spots with purple borders on leaves",
            "Rotting fruit with concentric rings",
            "Cankers on branches",
        ],
        "treatment": [
            "Remove mummified fruits and dead wood",
            "Apply copper-based or thiophanate-methyl fungicide",
        ],
        "prevention": [
            "Prune infected branches back to healthy wood",
            "Maintain orchard sanitation",
            "Avoid wounding the tree bark",
        ],
    },
    "Apple___Cedar_apple_rust": {
        "disease": "Cedar Apple Rust",
        "type": "Fungal Disease",
        "cause": "Gymnosporangium juniperi-virginianae",
        "symptoms": [
            "Bright orange-yellow spots on upper leaf surface",
            "Tube-like growths on leaf undersides",
            "Distorted or dropping fruit",
        ],
        "treatment": [
            "Apply fungicide (myclobutanil or propiconazole) in spring",
            "Remove nearby juniper/cedar trees if feasible",
        ],
        "prevention": [
            "Plant rust-resistant apple varieties",
            "Avoid planting apple and cedar trees near each other",
        ],
    },
    "Apple___healthy": {
        "disease": "Healthy Apple",
        "type": "Healthy",
        "cause": None,
        "symptoms": ["No visible disease signs — plant looks healthy"],
        "treatment": ["Continue regular watering and fertilisation"],
        "prevention": [
            "Monitor leaves weekly",
            "Maintain good orchard hygiene",
        ],
    },
    "Blueberry___healthy": {
        "disease": "Healthy Blueberry",
        "type": "Healthy",
        "cause": None,
        "symptoms": ["No disease detected"],
        "treatment": ["Maintain acidic soil (pH 4.5–5.5)", "Water regularly"],
        "prevention": ["Mulch around roots", "Inspect regularly for pests"],
    },
    "Cherry_(including_sour)___Powdery_mildew": {
        "disease": "Cherry Powdery Mildew",
        "type": "Fungal Disease",
        "cause": "Podosphaera clandestina",
        "symptoms": [
            "White powdery coating on young leaves and shoots",
            "Distorted leaf growth",
            "Premature leaf drop",
        ],
        "treatment": [
            "Apply sulfur-based or potassium bicarbonate fungicide",
            "Remove severely infected shoots",
        ],
        "prevention": [
            "Ensure good air circulation by pruning",
            "Avoid excess nitrogen fertiliser",
            "Water at the base, not overhead",
        ],
    },
    "Cherry_(including_sour)___healthy": {
        "disease": "Healthy Cherry",
        "type": "Healthy",
        "cause": None,
        "symptoms": ["No disease detected"],
        "treatment": ["Keep soil moist and well-drained"],
        "prevention": ["Regular pruning for airflow", "Annual fungicide spray as preventive"],
    },
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": {
        "disease": "Corn Gray Leaf Spot",
        "type": "Fungal Disease",
        "cause": "Cercospora zeae-maydis",
        "symptoms": [
            "Rectangular gray or tan lesions on leaves",
            "Lesions run parallel to leaf veins",
            "Severe cases cause premature leaf death",
        ],
        "treatment": [
            "Apply strobilurin or triazole fungicide",
            "Remove infected crop debris after harvest",
        ],
        "prevention": [
            "Rotate crops — avoid planting corn after corn",
            "Plant resistant hybrids",
            "Till under crop residue",
        ],
    },
    "Corn_(maize)___Common_rust_": {
        "disease": "Corn Common Rust",
        "type": "Fungal Disease",
        "cause": "Puccinia sorghi",
        "symptoms": [
            "Small, oval powdery pustules (brick-red) on both leaf surfaces",
            "Pustules turn dark brown as they mature",
        ],
        "treatment": [
            "Apply fungicide (e.g., propiconazole) if infection is severe",
        ],
        "prevention": [
            "Plant rust-resistant corn varieties",
            "Early planting can reduce exposure",
        ],
    },
    "Corn_(maize)___Northern_Leaf_Blight": {
        "disease": "Northern Leaf Blight",
        "type": "Fungal Disease",
        "cause": "Exserohilum turcicum",
        "symptoms": [
            "Long cigar-shaped, grayish-green lesions on leaves",
            "Lesions may have darker sporulation in the center",
        ],
        "treatment": [
            "Apply triazole or strobilurin fungicide at early stages",
            "Destroy infected residue",
        ],
        "prevention": [
            "Use resistant hybrids",
            "Practice crop rotation",
            "Deep tillage of corn residue",
        ],
    },
    "Corn_(maize)___healthy": {
        "disease": "Healthy Corn",
        "type": "Healthy",
        "cause": None,
        "symptoms": ["No disease detected"],
        "treatment": ["Ensure adequate nitrogen fertiliser", "Regular irrigation"],
        "prevention": ["Scout fields weekly", "Rotate crops each season"],
    },
    "Grape___Black_rot": {
        "disease": "Grape Black Rot",
        "type": "Fungal Disease",
        "cause": "Guignardia bidwellii",
        "symptoms": [
            "Small tan spots with dark margins on leaves",
            "Berries shrivel and turn black (mummified)",
            "Lesions on shoots and tendrils",
        ],
        "treatment": [
            "Remove and destroy infected mummified berries",
            "Apply mancozeb or myclobutanil fungicide",
        ],
        "prevention": [
            "Prune for open canopy and airflow",
            "Remove mummified fruit before budbreak",
            "Begin fungicide programme at bud swell",
        ],
    },
    "Grape___Esca_(Black_Measles)": {
        "disease": "Grape Esca (Black Measles)",
        "type": "Fungal Disease",
        "cause": "Phaeomoniella chlamydospora and related fungi",
        "symptoms": [
            "Interveinal chlorosis and necrosis on leaves",
            "Dark brown streaking in wood",
            "Berry surface shows dark spots ('measles')",
        ],
        "treatment": [
            "No cure — remove and destroy severely affected vines",
            "Protect pruning wounds with wound sealant",
        ],
        "prevention": [
            "Use certified disease-free planting material",
            "Make clean cuts and seal all pruning wounds",
            "Avoid large pruning cuts in wet weather",
        ],
    },
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": {
        "disease": "Grape Leaf Blight",
        "type": "Fungal Disease",
        "cause": "Isariopsis clavispora (Pseudocercospora vitis)",
        "symptoms": [
            "Angular dark brown spots on upper leaf surface",
            "Whitish sporulation on the underside",
            "Severe infection causes leaf drop",
        ],
        "treatment": [
            "Apply copper-based or mancozeb fungicide",
            "Remove badly infected leaves",
        ],
        "prevention": [
            "Maintain good air circulation",
            "Avoid wet foliage by using drip irrigation",
        ],
    },
    "Grape___healthy": {
        "disease": "Healthy Grape",
        "type": "Healthy",
        "cause": None,
        "symptoms": ["No disease detected"],
        "treatment": ["Maintain proper irrigation and fertilisation"],
        "prevention": ["Prune annually", "Scout for pests and diseases regularly"],
    },
    "Orange___Haunglongbing_(Citrus_greening)": {
        "disease": "Citrus Greening (HLB)",
        "type": "Bacterial Disease",
        "cause": "Candidatus Liberibacter asiaticus (spread by Asian citrus psyllid)",
        "symptoms": [
            "Yellow mottled leaves (blotchy mottle pattern)",
            "Fruit small, lopsided and bitter",
            "Premature fruit drop",
        ],
        "treatment": [
            "No cure available — remove and destroy infected trees",
            "Control psyllid vector with insecticides",
        ],
        "prevention": [
            "Use certified disease-free nursery stock",
            "Monitor and control psyllid populations",
            "Quarantine new plants before introducing to orchard",
        ],
    },
    "Peach___Bacterial_spot": {
        "disease": "Peach Bacterial Spot",
        "type": "Bacterial Disease",
        "cause": "Xanthomonas arboricola pv. pruni",
        "symptoms": [
            "Small water-soaked spots on leaves that turn brown",
            "Holes in leaves (shot-hole appearance)",
            "Sunken spots on fruit",
        ],
        "treatment": [
            "Apply copper hydroxide or oxytetracycline spray",
            "Remove severely infected twigs",
        ],
        "prevention": [
            "Plant resistant varieties",
            "Avoid overhead irrigation",
            "Apply copper spray at petal fall",
        ],
    },
    "Peach___healthy": {
        "disease": "Healthy Peach",
        "type": "Healthy",
        "cause": None,
        "symptoms": ["No disease detected"],
        "treatment": ["Regular watering and thinning of fruit"],
        "prevention": ["Annual copper spray as preventive", "Scout weekly"],
    },
    "Pepper,_bell___Bacterial_spot": {
        "disease": "Bell Pepper Bacterial Spot",
        "type": "Bacterial Disease",
        "cause": "Xanthomonas campestris pv. vesicatoria",
        "symptoms": [
            "Water-soaked spots on leaves, turning brown with yellow halo",
            "Raised scabby spots on fruit",
            "Defoliation in severe cases",
        ],
        "treatment": [
            "Apply copper-based bactericide",
            "Remove infected plant material",
        ],
        "prevention": [
            "Use certified disease-free seed",
            "Avoid working in wet fields",
            "Rotate with non-solanaceous crops",
        ],
    },
    "Pepper,_bell___healthy": {
        "disease": "Healthy Bell Pepper",
        "type": "Healthy",
        "cause": None,
        "symptoms": ["No disease detected"],
        "treatment": ["Consistent irrigation, avoid waterlogging"],
        "prevention": ["Scout regularly", "Maintain plant spacing for airflow"],
    },
    "Potato___Early_blight": {
        "disease": "Potato Early Blight",
        "type": "Fungal Disease",
        "cause": "Alternaria solani",
        "symptoms": [
            "Dark brown spots with concentric rings (target-board pattern)",
            "Yellow halo around lesions",
            "Lower/older leaves affected first",
        ],
        "treatment": [
            "Apply chlorothalonil or mancozeb fungicide",
            "Remove infected leaves promptly",
        ],
        "prevention": [
            "Rotate crops — avoid potato after potato",
            "Use certified seed potatoes",
            "Maintain adequate plant nutrition",
        ],
    },
    "Potato___Late_blight": {
        "disease": "Potato Late Blight",
        "type": "Oomycete Disease",
        "cause": "Phytophthora infestans",
        "symptoms": [
            "Irregular water-soaked lesions turning dark brown",
            "White mold on underside of leaves in humid conditions",
            "Rapid collapse of foliage",
        ],
        "treatment": [
            "Remove and destroy infected plants immediately",
            "Apply metalaxyl or copper-based fungicide",
        ],
        "prevention": [
            "Plant resistant varieties",
            "Avoid overhead irrigation",
            "Destroy infected volunteer plants and crop debris",
        ],
    },
    "Potato___healthy": {
        "disease": "Healthy Potato",
        "type": "Healthy",
        "cause": None,
        "symptoms": ["No disease detected"],
        "treatment": ["Ensure consistent soil moisture and hilling"],
        "prevention": ["Monitor regularly", "Use certified seed potatoes"],
    },
    "Raspberry___healthy": {
        "disease": "Healthy Raspberry",
        "type": "Healthy",
        "cause": None,
        "symptoms": ["No disease detected"],
        "treatment": ["Regular pruning of old canes", "Consistent watering"],
        "prevention": ["Inspect weekly for pests and disease signs"],
    },
    "Soybean___healthy": {
        "disease": "Healthy Soybean",
        "type": "Healthy",
        "cause": None,
        "symptoms": ["No disease detected"],
        "treatment": ["Adequate phosphorus and potassium fertilisation"],
        "prevention": ["Rotate crops", "Scout fields regularly"],
    },
    "Squash___Powdery_mildew": {
        "disease": "Squash Powdery Mildew",
        "type": "Fungal Disease",
        "cause": "Podosphaera xanthii / Erysiphe cichoracearum",
        "symptoms": [
            "White powdery patches on upper leaf surface",
            "Leaves turn yellow and dry out",
            "Reduced fruit yield",
        ],
        "treatment": [
            "Apply sulfur or potassium bicarbonate fungicide",
            "Remove badly infected leaves",
        ],
        "prevention": [
            "Plant resistant varieties",
            "Space plants for good airflow",
            "Avoid excess nitrogen",
        ],
    },
    "Strawberry___Leaf_scorch": {
        "disease": "Strawberry Leaf Scorch",
        "type": "Fungal Disease",
        "cause": "Diplocarpon earlianum",
        "symptoms": [
            "Small purple spots on upper leaf surface",
            "Spots enlarge and coalesce, giving scorched look",
            "Severe infection causes leaf death",
        ],
        "treatment": [
            "Remove infected leaves",
            "Apply captan or copper fungicide",
        ],
        "prevention": [
            "Plant resistant varieties",
            "Renovate beds after fruiting season",
            "Avoid overhead watering",
        ],
    },
    "Strawberry___healthy": {
        "disease": "Healthy Strawberry",
        "type": "Healthy",
        "cause": None,
        "symptoms": ["No disease detected"],
        "treatment": ["Keep soil moist, mulch to retain moisture"],
        "prevention": ["Scout weekly", "Renovate beds annually"],
    },
    "Tomato___Bacterial_spot": {
        "disease": "Tomato Bacterial Spot",
        "type": "Bacterial Disease",
        "cause": "Xanthomonas perforans",
        "symptoms": [
            "Small, water-soaked spots on leaves and fruit",
            "Spots turn dark with yellow halo",
            "Defoliation in severe cases",
        ],
        "treatment": [
            "Apply copper-based bactericide",
            "Remove and destroy infected plant material",
        ],
        "prevention": [
            "Use disease-free seed or transplants",
            "Rotate crops away from tomato family",
            "Avoid overhead irrigation",
        ],
    },
    "Tomato___Early_blight": {
        "disease": "Tomato Early Blight",
        "type": "Fungal Disease",
        "cause": "Alternaria solani",
        "symptoms": [
            "Dark concentric ring lesions (target pattern) on older leaves",
            "Yellow halo around lesions",
            "Lower leaves affected first",
        ],
        "treatment": [
            "Apply chlorothalonil or mancozeb fungicide",
            "Remove infected leaves and debris",
        ],
        "prevention": [
            "Mulch soil to reduce splash",
            "Stake plants to improve airflow",
            "Rotate with non-solanaceous crops",
        ],
    },
    "Tomato___Late_blight": {
        "disease": "Tomato Late Blight",
        "type": "Oomycete Disease",
        "cause": "Phytophthora infestans",
        "symptoms": [
            "Water-soaked dark lesions on leaves and stems",
            "White fuzzy mold on undersides in damp weather",
            "Rapid browning and plant collapse",
        ],
        "treatment": [
            "Remove infected plants immediately to prevent spread",
            "Apply metalaxyl-M or copper fungicide",
        ],
        "prevention": [
            "Plant certified disease-free transplants",
            "Avoid overhead watering",
            "Destroy volunteer tomato plants",
        ],
    },
    "Tomato___Leaf_Mold": {
        "disease": "Tomato Leaf Mold",
        "type": "Fungal Disease",
        "cause": "Passalora fulva (Cladosporium fulvum)",
        "symptoms": [
            "Pale green to yellow patches on upper leaf surface",
            "Olive-green to grayish velvety mold on undersides",
            "Leaves curl and die in severe cases",
        ],
        "treatment": [
            "Improve ventilation in greenhouses",
            "Apply chlorothalonil or mancozeb",
        ],
        "prevention": [
            "Plant resistant varieties",
            "Maintain humidity below 85%",
            "Space plants adequately",
        ],
    },
    "Tomato___Septoria_leaf_spot": {
        "disease": "Tomato Septoria Leaf Spot",
        "type": "Fungal Disease",
        "cause": "Septoria lycopersici",
        "symptoms": [
            "Many small circular spots with dark borders and light centers",
            "Lower leaves affected first",
            "Severe defoliation from the bottom up",
        ],
        "treatment": [
            "Apply copper or chlorothalonil fungicide",
            "Remove infected lower leaves",
        ],
        "prevention": [
            "Mulch around plants",
            "Rotate crops",
            "Avoid working plants when wet",
        ],
    },
    "Tomato___Spider_mites Two-spotted_spider_mite": {
        "disease": "Tomato Spider Mites",
        "type": "Pest Infestation",
        "cause": "Tetranychus urticae (Two-spotted spider mite)",
        "symptoms": [
            "Tiny pale speckling or bronzing on leaves",
            "Webbing visible on undersides",
            "Leaves turn yellow and dry out",
        ],
        "treatment": [
            "Apply miticide (abamectin or bifenazate)",
            "Use insecticidal soap or neem oil for mild infestations",
        ],
        "prevention": [
            "Maintain adequate irrigation — mites thrive in dry conditions",
            "Encourage natural predators (predatory mites)",
            "Scout plants regularly, especially in hot dry weather",
        ],
    },
    "Tomato___Target_Spot": {
        "disease": "Tomato Target Spot",
        "type": "Fungal Disease",
        "cause": "Corynespora cassiicola",
        "symptoms": [
            "Circular brown lesions with concentric rings on leaves",
            "Dark brown spots on fruit",
            "Defoliation when severe",
        ],
        "treatment": [
            "Apply azoxystrobin or tebuconazole fungicide",
            "Remove infected leaves and fruit",
        ],
        "prevention": [
            "Plant resistant varieties",
            "Avoid overhead irrigation",
            "Rotate crops annually",
        ],
    },
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": {
        "disease": "Tomato Yellow Leaf Curl Virus",
        "type": "Viral Disease",
        "cause": "TYLCV — spread by whitefly (Bemisia tabaci)",
        "symptoms": [
            "Leaves curl upward and turn yellow, especially at edges",
            "Stunted plant growth",
            "Severely reduced fruit set",
        ],
        "treatment": [
            "No cure — remove and destroy infected plants",
            "Control whitefly population with insecticides or yellow sticky traps",
        ],
        "prevention": [
            "Plant resistant varieties",
            "Use reflective mulches to deter whiteflies",
            "Use fine mesh nets in nursery",
        ],
    },
    "Tomato___Tomato_mosaic_virus": {
        "disease": "Tomato Mosaic Virus",
        "type": "Viral Disease",
        "cause": "ToMV — spread by contact (sap transmission)",
        "symptoms": [
            "Mosaic pattern of light and dark green on leaves",
            "Distorted, curling leaves",
            "Stunted growth and reduced yield",
        ],
        "treatment": [
            "No chemical cure — remove infected plants immediately",
            "Disinfect tools with bleach or alcohol between plants",
        ],
        "prevention": [
            "Use certified virus-free seed",
            "Wash hands before handling plants",
            "Control aphid vectors",
        ],
    },
    "Tomato___healthy": {
        "disease": "Healthy Tomato",
        "type": "Healthy",
        "cause": None,
        "symptoms": ["No disease detected — plant appears healthy"],
        "treatment": ["Continue regular watering and fertilisation"],
        "prevention": [
            "Scout weekly for early disease signs",
            "Rotate crops each season",
            "Stake plants to improve airflow",
        ],
    },
}

# ---------------------------------------------------------------------------
# Hindi guidance database
# ---------------------------------------------------------------------------
GUIDANCE_HI = {
    "Apple___Apple_scab": {
        "disease": "सेब स्कैब",
        "type": "फफूंद रोग",
        "cause": "Venturia inaequalis फफूंद",
        "symptoms": ["पत्तियों पर जैतून-हरे या भूरे खुरदुरे धब्बे", "पत्तियाँ मुड़ सकती हैं और जल्दी गिर सकती हैं"],
        "treatment": ["वसंत में कवकनाशी (कैप्टान या मैन्कोज़ेब) छिड़कें", "संक्रमित गिरी पत्तियों को नष्ट करें"],
        "prevention": ["स्कैब-प्रतिरोधी किस्में लगाएं", "वायु संचार के लिए पेड़ों की छंटाई करें"],
    },
    "Apple___Black_rot": {
        "disease": "सेब काला सड़न",
        "type": "फफूंद रोग",
        "cause": "Botryosphaeria obtusa फफूंद",
        "symptoms": ["पत्तियों पर गोल भूरे धब्बे बैंगनी किनारों के साथ", "फल सड़ते हैं"],
        "treatment": ["सूखे फल और लकड़ी हटाएं", "तांबा-आधारित कवकनाशी लगाएं"],
        "prevention": ["संक्रमित शाखाएं काटें", "बगीचे की स्वच्छता बनाए रखें"],
    },
    "Apple___Cedar_apple_rust": {
        "disease": "सेब सीडर रस्ट",
        "type": "फफूंद रोग",
        "cause": "Gymnosporangium juniperi-virginianae",
        "symptoms": ["पत्तियों पर चमकीले नारंगी-पीले धब्बे", "पत्तियों के नीचे नली जैसी वृद्धि"],
        "treatment": ["वसंत में myclobutanil कवकनाशी लगाएं", "निकटवर्ती देवदार/जुनिपर पेड़ हटाएं"],
        "prevention": ["रस्ट-प्रतिरोधी सेब की किस्में लगाएं"],
    },
    "Apple___healthy": {
        "disease": "स्वस्थ सेब",
        "type": "स्वस्थ",
        "cause": None,
        "symptoms": ["कोई रोग नहीं दिखा — पौधा स्वस्थ है"],
        "treatment": ["नियमित सिंचाई और उर्वरक जारी रखें"],
        "prevention": ["साप्ताहिक पत्तियों की जांच करें"],
    },
    "Blueberry___healthy": {
        "disease": "स्वस्थ ब्लूबेरी",
        "type": "स्वस्थ",
        "cause": None,
        "symptoms": ["कोई रोग नहीं"],
        "treatment": ["अम्लीय मिट्टी बनाए रखें (pH 4.5–5.5)"],
        "prevention": ["जड़ों के आसपास मल्चिंग करें"],
    },
    "Cherry_(including_sour)___Powdery_mildew": {
        "disease": "चेरी पाउडरी मिल्ड्यू",
        "type": "फफूंद रोग",
        "cause": "Podosphaera clandestina",
        "symptoms": ["युवा पत्तियों पर सफेद पाउडर जैसी परत", "पत्तियाँ मुड़ती और समय से पहले गिरती हैं"],
        "treatment": ["सल्फर-आधारित कवकनाशी लगाएं", "बुरी तरह संक्रमित शाखाएं हटाएं"],
        "prevention": ["छंटाई से वायु संचार बढ़ाएं", "अत्यधिक नाइट्रोजन खाद से बचें"],
    },
    "Cherry_(including_sour)___healthy": {
        "disease": "स्वस्थ चेरी",
        "type": "स्वस्थ",
        "cause": None,
        "symptoms": ["कोई रोग नहीं"],
        "treatment": ["मिट्टी नम और अच्छी तरह से सूखी रखें"],
        "prevention": ["वार्षिक निवारक कवकनाशी छिड़काव"],
    },
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": {
        "disease": "मक्का ग्रे लीफ स्पॉट",
        "type": "फफूंद रोग",
        "cause": "Cercospora zeae-maydis",
        "symptoms": ["पत्तियों पर आयताकार भूरे-धूसर धब्बे", "धब्बे नसों के समानांतर होते हैं"],
        "treatment": ["कवकनाशी छिड़काव करें", "फसल अवशेष हटाएं"],
        "prevention": ["फसल चक्र अपनाएं", "प्रतिरोधी संकर किस्में लगाएं"],
    },
    "Corn_(maize)___Common_rust_": {
        "disease": "मक्का सामान्य रस्ट",
        "type": "फफूंद रोग",
        "cause": "Puccinia sorghi",
        "symptoms": ["दोनों पत्ती सतहों पर छोटे ईंट-लाल पुस्ट्यूल", "परिपक्व होने पर गहरे भूरे हो जाते हैं"],
        "treatment": ["गंभीर संक्रमण पर propiconazole कवकनाशी लगाएं"],
        "prevention": ["रस्ट-प्रतिरोधी किस्में लगाएं"],
    },
    "Corn_(maize)___Northern_Leaf_Blight": {
        "disease": "नॉर्दर्न लीफ ब्लाइट",
        "type": "फफूंद रोग",
        "cause": "Exserohilum turcicum",
        "symptoms": ["पत्तियों पर लंबे सिगार जैसे धूसर-हरे घाव"],
        "treatment": ["प्रारंभिक अवस्था में triazole कवकनाशी लगाएं"],
        "prevention": ["प्रतिरोधी संकर किस्में उपयोग करें", "फसल चक्र अपनाएं"],
    },
    "Corn_(maize)___healthy": {
        "disease": "स्वस्थ मक्का",
        "type": "स्वस्थ",
        "cause": None,
        "symptoms": ["कोई रोग नहीं"],
        "treatment": ["पर्याप्त नाइट्रोजन खाद और सिंचाई"],
        "prevention": ["साप्ताहिक खेत की जांच करें"],
    },
    "Grape___Black_rot": {
        "disease": "अंगूर काला सड़न",
        "type": "फफूंद रोग",
        "cause": "Guignardia bidwellii",
        "symptoms": ["पत्तियों पर काले किनारों वाले छोटे धब्बे", "बेरी सिकुड़ कर काली हो जाती हैं"],
        "treatment": ["संक्रमित ममीकृत फल नष्ट करें", "mancozeb कवकनाशी लगाएं"],
        "prevention": ["खुले कैनोपी के लिए छंटाई करें", "कली फूटने से पहले ममीकृत फल हटाएं"],
    },
    "Grape___Esca_(Black_Measles)": {
        "disease": "अंगूर एस्का (ब्लैक मीसल्स)",
        "type": "फफूंद रोग",
        "cause": "Phaeomoniella chlamydospora और संबंधित फफूंद",
        "symptoms": ["पत्तियों पर पीलापन और नेक्रोसिस", "लकड़ी में गहरे भूरे धारियां"],
        "treatment": ["कोई उपचार नहीं — गंभीर बेलें उखाड़ें", "छंटाई घावों को सील करें"],
        "prevention": ["प्रमाणित रोग-मुक्त पौधे लगाएं", "सभी छंटाई घावों को सील करें"],
    },
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": {
        "disease": "अंगूर पत्ती झुलसा",
        "type": "फफूंद रोग",
        "cause": "Isariopsis clavispora",
        "symptoms": ["ऊपरी पत्ती सतह पर कोणीय गहरे भूरे धब्बे", "नीचे सफेद बीजाणु"],
        "treatment": ["तांबा-आधारित कवकनाशी लगाएं"],
        "prevention": ["ड्रिप सिंचाई उपयोग करें", "वायु संचार बनाए रखें"],
    },
    "Grape___healthy": {
        "disease": "स्वस्थ अंगूर",
        "type": "स्वस्थ",
        "cause": None,
        "symptoms": ["कोई रोग नहीं"],
        "treatment": ["उचित सिंचाई और खाद बनाए रखें"],
        "prevention": ["वार्षिक छंटाई करें", "नियमित निरीक्षण करें"],
    },
    "Orange___Haunglongbing_(Citrus_greening)": {
        "disease": "सिट्रस ग्रीनिंग (HLB)",
        "type": "जीवाणु रोग",
        "cause": "Candidatus Liberibacter asiaticus (एशियाई सिट्रस साइलिड द्वारा फैलता है)",
        "symptoms": ["पत्तियों पर पीला धब्बेदार पैटर्न", "फल छोटे, असमान और कड़वे", "समय से पहले फल गिरना"],
        "treatment": ["कोई इलाज नहीं — संक्रमित पेड़ उखाड़ें", "साइलिड कीट पर कीटनाशक से नियंत्रण करें"],
        "prevention": ["प्रमाणित रोग-मुक्त पौध उपयोग करें", "नई पौधों को क्वारेंटाइन करें"],
    },
    "Peach___Bacterial_spot": {
        "disease": "आड़ू बैक्टीरियल स्पॉट",
        "type": "जीवाणु रोग",
        "cause": "Xanthomonas arboricola pv. pruni",
        "symptoms": ["पत्तियों पर छोटे पानी-भरे धब्बे जो भूरे हो जाते हैं", "पत्तियों में छेद (शॉट-होल)", "फल पर धंसे हुए धब्बे"],
        "treatment": ["copper hydroxide स्प्रे लगाएं", "बुरी तरह संक्रमित टहनियां हटाएं"],
        "prevention": ["प्रतिरोधी किस्में लगाएं", "ऊपरी सिंचाई से बचें"],
    },
    "Peach___healthy": {
        "disease": "स्वस्थ आड़ू",
        "type": "स्वस्थ",
        "cause": None,
        "symptoms": ["कोई रोग नहीं"],
        "treatment": ["नियमित सिंचाई और फल पतला करना"],
        "prevention": ["साप्ताहिक निरीक्षण करें"],
    },
    "Pepper,_bell___Bacterial_spot": {
        "disease": "शिमला मिर्च बैक्टीरियल स्पॉट",
        "type": "जीवाणु रोग",
        "cause": "Xanthomonas campestris pv. vesicatoria",
        "symptoms": ["पत्तियों पर पीले घेरे वाले भूरे धब्बे", "फल पर उभरे खुरदुरे धब्बे"],
        "treatment": ["तांबा-आधारित जीवाणुनाशक लगाएं", "संक्रमित पौध सामग्री हटाएं"],
        "prevention": ["प्रमाणित बीज उपयोग करें", "फसल चक्र अपनाएं"],
    },
    "Pepper,_bell___healthy": {
        "disease": "स्वस्थ शिमला मिर्च",
        "type": "स्वस्थ",
        "cause": None,
        "symptoms": ["कोई रोग नहीं"],
        "treatment": ["नियमित सिंचाई, जलभराव से बचें"],
        "prevention": ["नियमित निरीक्षण करें"],
    },
    "Potato___Early_blight": {
        "disease": "आलू अगेती झुलसा",
        "type": "फफूंद रोग",
        "cause": "Alternaria solani",
        "symptoms": ["केंद्रित छल्लों वाले गहरे भूरे धब्बे (लक्ष्य-पैटर्न)", "पुरानी पत्तियाँ पहले प्रभावित होती हैं"],
        "treatment": ["chlorothalonil या mancozeb कवकनाशी लगाएं", "संक्रमित पत्तियाँ तुरंत हटाएं"],
        "prevention": ["फसल चक्र अपनाएं", "प्रमाणित बीज आलू उपयोग करें"],
    },
    "Potato___Late_blight": {
        "disease": "आलू पछेती झुलसा",
        "type": "ऊमीसीट रोग",
        "cause": "Phytophthora infestans",
        "symptoms": ["पत्तियों पर पानी-भरे अनियमित घाव जो काले हो जाते हैं", "नम स्थितियों में पत्तियों के नीचे सफेद फफूंद"],
        "treatment": ["संक्रमित पौधे तुरंत हटाएं और नष्ट करें", "metalaxyl या तांबा-आधारित कवकनाशी लगाएं"],
        "prevention": ["प्रतिरोधी किस्में लगाएं", "ऊपरी सिंचाई से बचें"],
    },
    "Potato___healthy": {
        "disease": "स्वस्थ आलू",
        "type": "स्वस्थ",
        "cause": None,
        "symptoms": ["कोई रोग नहीं"],
        "treatment": ["मिट्टी की नमी बनाए रखें"],
        "prevention": ["प्रमाणित बीज आलू उपयोग करें"],
    },
    "Raspberry___healthy": {
        "disease": "स्वस्थ रास्पबेरी",
        "type": "स्वस्थ",
        "cause": None,
        "symptoms": ["कोई रोग नहीं"],
        "treatment": ["पुरानी डंठलों की नियमित छंटाई"],
        "prevention": ["साप्ताहिक कीट और रोग निरीक्षण"],
    },
    "Soybean___healthy": {
        "disease": "स्वस्थ सोयाबीन",
        "type": "स्वस्थ",
        "cause": None,
        "symptoms": ["कोई रोग नहीं"],
        "treatment": ["पर्याप्त फास्फोरस और पोटेशियम खाद"],
        "prevention": ["फसल चक्र अपनाएं"],
    },
    "Squash___Powdery_mildew": {
        "disease": "स्क्वैश पाउडरी मिल्ड्यू",
        "type": "फफूंद रोग",
        "cause": "Podosphaera xanthii",
        "symptoms": ["पत्तियों पर सफेद पाउडर जैसे धब्बे", "पत्तियाँ पीली होकर सूख जाती हैं"],
        "treatment": ["सल्फर कवकनाशी लगाएं", "बुरी तरह संक्रमित पत्तियाँ हटाएं"],
        "prevention": ["प्रतिरोधी किस्में लगाएं", "वायु संचार के लिए उचित दूरी रखें"],
    },
    "Strawberry___Leaf_scorch": {
        "disease": "स्ट्रॉबेरी पत्ती झुलसा",
        "type": "फफूंद रोग",
        "cause": "Diplocarpon earlianum",
        "symptoms": ["ऊपरी पत्ती सतह पर छोटे बैंगनी धब्बे", "धब्बे बड़े होकर झुलसा जैसे लगते हैं"],
        "treatment": ["संक्रमित पत्तियाँ हटाएं", "captan या तांबा कवकनाशी लगाएं"],
        "prevention": ["प्रतिरोधी किस्में लगाएं", "ऊपरी सिंचाई से बचें"],
    },
    "Strawberry___healthy": {
        "disease": "स्वस्थ स्ट्रॉबेरी",
        "type": "स्वस्थ",
        "cause": None,
        "symptoms": ["कोई रोग नहीं"],
        "treatment": ["मिट्टी नम रखें, मल्चिंग करें"],
        "prevention": ["साप्ताहिक निरीक्षण करें"],
    },
    "Tomato___Bacterial_spot": {
        "disease": "टमाटर बैक्टीरियल स्पॉट",
        "type": "जीवाणु रोग",
        "cause": "Xanthomonas perforans",
        "symptoms": ["पत्तियों और फल पर पानी-भरे छोटे धब्बे", "धब्बे पीले घेरे के साथ काले होते हैं"],
        "treatment": ["तांबा-आधारित जीवाणुनाशक लगाएं", "संक्रमित पौध सामग्री नष्ट करें"],
        "prevention": ["रोग-मुक्त बीज/पौध उपयोग करें", "फसल चक्र अपनाएं"],
    },
    "Tomato___Early_blight": {
        "disease": "टमाटर अगेती झुलसा",
        "type": "फफूंद रोग",
        "cause": "Alternaria solani",
        "symptoms": ["पुरानी पत्तियों पर केंद्रित छल्लों वाले गहरे धब्बे", "पीला घेरा धब्बों के चारों ओर"],
        "treatment": ["chlorothalonil या mancozeb कवकनाशी लगाएं", "संक्रमित पत्तियाँ हटाएं"],
        "prevention": ["मल्चिंग करें", "फसल चक्र अपनाएं"],
    },
    "Tomato___Late_blight": {
        "disease": "टमाटर पछेती झुलसा",
        "type": "ऊमीसीट रोग",
        "cause": "Phytophthora infestans",
        "symptoms": ["पत्तियों और तनों पर पानी-भरे काले घाव", "नम मौसम में सफेद फफूंद"],
        "treatment": ["संक्रमित पौधे तुरंत हटाएं", "metalaxyl-M या तांबा कवकनाशी लगाएं"],
        "prevention": ["प्रमाणित रोग-मुक्त पौध लगाएं", "ऊपरी सिंचाई से बचें"],
    },
    "Tomato___Leaf_Mold": {
        "disease": "टमाटर पत्ती फफूंद",
        "type": "फफूंद रोग",
        "cause": "Passalora fulva",
        "symptoms": ["ऊपरी पत्ती पर हल्के पीले धब्बे", "नीचे जैतून-हरी मखमली फफूंद"],
        "treatment": ["ग्रीनहाउस में हवादारी बढ़ाएं", "chlorothalonil लगाएं"],
        "prevention": ["प्रतिरोधी किस्में लगाएं", "नमी 85% से कम रखें"],
    },
    "Tomato___Septoria_leaf_spot": {
        "disease": "टमाटर सेप्टोरिया लीफ स्पॉट",
        "type": "फफूंद रोग",
        "cause": "Septoria lycopersici",
        "symptoms": ["कई छोटे गोल धब्बे हल्के केंद्र और गहरे किनारों के साथ", "नीचे से पत्तियाँ प्रभावित होती हैं"],
        "treatment": ["तांबा या chlorothalonil कवकनाशी लगाएं"],
        "prevention": ["मल्चिंग करें", "फसल चक्र अपनाएं"],
    },
    "Tomato___Spider_mites Two-spotted_spider_mite": {
        "disease": "टमाटर स्पाइडर माइट्स",
        "type": "कीट संक्रमण",
        "cause": "Tetranychus urticae (दो-धब्बेदार मकड़ी घुन)",
        "symptoms": ["पत्तियों पर छोटे पीले धब्बे या कांस्य रंग", "नीचे जाले दिखते हैं"],
        "treatment": ["miticide (abamectin) लगाएं", "नीम तेल या insecticidal soap हल्के मामलों में"],
        "prevention": ["पर्याप्त सिंचाई बनाए रखें — गर्म और शुष्क में माइट्स बढ़ते हैं"],
    },
    "Tomato___Target_Spot": {
        "disease": "टमाटर टारगेट स्पॉट",
        "type": "फफूंद रोग",
        "cause": "Corynespora cassiicola",
        "symptoms": ["पत्तियों पर केंद्रित छल्लों वाले गोल भूरे घाव", "फल पर गहरे भूरे धब्बे"],
        "treatment": ["azoxystrobin कवकनाशी लगाएं", "संक्रमित पत्तियाँ और फल हटाएं"],
        "prevention": ["प्रतिरोधी किस्में लगाएं", "फसल चक्र अपनाएं"],
    },
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": {
        "disease": "टमाटर येलो लीफ कर्ल वायरस",
        "type": "वायरल रोग",
        "cause": "TYLCV — सफेद मक्खी (Bemisia tabaci) द्वारा फैलता है",
        "symptoms": ["पत्तियाँ ऊपर की ओर मुड़ती और पीली होती हैं", "पौधे बौने रह जाते हैं", "फल बहुत कम लगते हैं"],
        "treatment": ["कोई इलाज नहीं — संक्रमित पौधे हटाएं", "सफेद मक्खी पर कीटनाशक से नियंत्रण करें"],
        "prevention": ["प्रतिरोधी किस्में लगाएं", "परावर्तक मल्च उपयोग करें"],
    },
    "Tomato___Tomato_mosaic_virus": {
        "disease": "टमाटर मोज़ेक वायरस",
        "type": "वायरल रोग",
        "cause": "ToMV — संपर्क (रस प्रसारण) से फैलता है",
        "symptoms": ["पत्तियों पर हल्के-गहरे हरे मोज़ेक पैटर्न", "पत्तियाँ मुड़ती और विकृत होती हैं"],
        "treatment": ["कोई रासायनिक इलाज नहीं — संक्रमित पौधे तुरंत हटाएं", "औजारों को ब्लीच से कीटाणुरहित करें"],
        "prevention": ["प्रमाणित वायरस-मुक्त बीज उपयोग करें", "पौधों को छूने से पहले हाथ धोएं"],
    },
    "Tomato___healthy": {
        "disease": "स्वस्थ टमाटर",
        "type": "स्वस्थ",
        "cause": None,
        "symptoms": ["कोई रोग नहीं — पौधा स्वस्थ दिखता है"],
        "treatment": ["नियमित सिंचाई और खाद जारी रखें"],
        "prevention": ["साप्ताहिक निरीक्षण करें", "फसल चक्र अपनाएं"],
    },
}

DISCLAIMER_EN = (
    "CropCare AI is an experimental tool. Results are based on image pattern matching "
    "and are not a substitute for professional agronomic advice. Always confirm uncertain "
    "diagnoses with a local agricultural expert before applying any treatment."
)
DISCLAIMER_HI = (
    "CropCare AI एक प्रायोगिक उपकरण है। परिणाम छवि पैटर्न मिलान पर आधारित हैं और पेशेवर "
    "कृषि सलाह का विकल्प नहीं हैं। कोई भी उपचार लागू करने से पहले स्थानीय कृषि विशेषज्ञ से सलाह लें।"
)

IMG_SIZE = (224, 224)
MODEL_PATH = os.path.join(os.path.dirname(__file__), "crop_model.keras")

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------
app = Flask(__name__)
CORS(app, resources={r"/api/*": {"origins": "*"}})
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("cropcare")


def get_model():
    """Load the Keras model once and cache it."""
    global _model, _model_load_error
    if _model is not None:
        return _model
    if _model_load_error:
        raise RuntimeError(_model_load_error)
    try:
        import tensorflow as tf  # noqa: PLC0415
        logger.info("Loading Keras model from %s …", MODEL_PATH)
        _model = tf.keras.models.load_model(MODEL_PATH)
        logger.info("Model loaded. Output classes: %d", len(CLASS_NAMES))
        return _model
    except Exception as exc:
        _model_load_error = str(exc)
        logger.error("Failed to load model: %s", exc)
        raise


def get_guidance(class_name: str, language: str = "en") -> dict | None:
    db = GUIDANCE_HI if language == "hi" else GUIDANCE_EN
    return db.get(class_name)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/api/health", methods=["GET"])
def health():
    try:
        get_model()
        return jsonify({
            "status": "ok",
            "model_ready": True,
            "classes": len(CLASS_NAMES),
            "message": "Model is loaded and ready.",
        })
    except Exception as exc:
        return jsonify({
            "status": "error",
            "model_ready": False,
            "classes": 0,
            "message": str(exc),
        }), 503


@app.route("/api/predict", methods=["POST"])
def predict():
    # --- validate request ---
    if "image" not in request.files:
        return jsonify({"success": False, "message": "No image file provided."}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"success": False, "message": "Empty filename."}), 400

    language = request.form.get("language", "en")

    try:
        model = get_model()
    except Exception as exc:
        return jsonify({"success": False, "message": f"Model unavailable: {exc}"}), 503

    try:
        # --- preprocess ---
        img_bytes = file.read()
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        img = img.resize(IMG_SIZE)
        img_array = np.array(img, dtype=np.float32)
        img_array = np.expand_dims(img_array, axis=0)
        # MobileNetV2-style preprocessing (scale to [-1, 1])
        img_array = img_array / 127.5 - 1.0

        # --- predict ---
        preds = model.predict(img_array, verbose=0)[0]
        top_indices = np.argsort(preds)[::-1][:5]

        predictions = [
            {
                "class_name": CLASS_NAMES[i],
                "confidence": float(preds[i]),
            }
            for i in top_indices
        ]

        best_class = CLASS_NAMES[top_indices[0]]
        best_conf = float(preds[top_indices[0]])

        guidance = get_guidance(best_class, language)
        disclaimer = DISCLAIMER_HI if language == "hi" else DISCLAIMER_EN

        return jsonify({
            "success": True,
            "predicted_class": best_class,
            "confidence": best_conf,
            "predictions": predictions,
            "guidance": guidance,
            "disclaimer": disclaimer,
        })

    except Exception:
        logger.error("Prediction error:\n%s", traceback.format_exc())
        return jsonify({
            "success": False,
            "message": "Could not process the image. Please try another image.",
        }), 500


@app.route("/api/guidance", methods=["POST"])
def guidance_route():
    body = request.get_json(silent=True) or {}
    predicted_class = body.get("predicted_class", "")
    language = body.get("language", "en")

    if not predicted_class:
        return jsonify({"success": False, "message": "predicted_class is required."}), 400

    guidance = get_guidance(predicted_class, language)
    if guidance is None:
        return jsonify({
            "success": False,
            "message": f"No guidance found for class: {predicted_class}",
        }), 404

    disclaimer = DISCLAIMER_HI if language == "hi" else DISCLAIMER_EN
    return jsonify({
        "success": True,
        "guidance": guidance,
        "disclaimer": disclaimer,
    })


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Pre-load model on startup so the first request isn't slow
    try:
        get_model()
    except Exception as e:
        logger.warning("Model not pre-loaded at startup: %s", e)

    app.run(host="0.0.0.0", port=5000, debug=False)
