const BACKEND_URL = "http://127.0.0.1:5000";
const MAX_FILE_SIZE = 10 * 1024 * 1024;
const HISTORY_KEY = "cropcare_scan_history";
const CONFIDENCE_THRESHOLD = 0.70;

const uiText = {
  en: {
    choose: "Browse image",
    analyze: "Analyze leaf with AI",
    analyzing: "Analyzing leaf...",
    select: "Select a leaf image to begin.",
    modelReady: "MODEL CONNECTED",
    modelLoading: "CONNECTING TO MODEL...",
    modelError: "MODEL NOT CONNECTED",
    high: "HIGH MODEL SCORE",
    uncertain: "UNCERTAIN RESULT",
    healthy: "HEALTHY CLASS",
    historyEmpty: "No scans yet. Your completed scans will appear here.",
    records: "RECORDS",
    clearConfirm: "Clear all saved scan history?",
    invalidImage: "Please select a valid image file.",
    tooLarge: "Image must be smaller than 10 MB.",
    modelMissing: "The backend or trained model is unavailable. Start the backend and ensure its model artifacts are installed.",
    scanError: "Could not analyze this image. Please try another clear image.",
    lowConfidence: "The model score is below the confidence threshold. Treat this result as uncertain.",
    unknown: "No care guide is available for this model class.",
    scanComplete: "Analysis complete. Review the report below.",
    scanToast: "Leaf analysis complete.",
    noHistory: "There is no scan history to clear.",
    historyCleared: "Scan history cleared.",
    noGuidance: "No matching care guide was found for this model class."
  },
  hi: {
    choose: "फोटो चुनें",
    analyze: "AI से पत्ती जाँचें",
    analyzing: "पत्ती की जाँच हो रही है...",
    select: "शुरू करने के लिए पत्ती की फोटो चुनें।",
    modelReady: "मॉडल जुड़ गया",
    modelLoading: "मॉडल से जुड़ रहे हैं...",
    modelError: "मॉडल कनेक्ट नहीं हुआ",
    high: "उच्च मॉडल स्कोर",
    uncertain: "अनिश्चित परिणाम",
    healthy: "स्वस्थ श्रेणी",
    historyEmpty: "अभी कोई स्कैन नहीं है। आपके स्कैन यहाँ दिखाई देंगे।",
    records: "रिकॉर्ड",
    clearConfirm: "क्या आप सभी सेव किए गए स्कैन हटाना चाहते हैं?",
    invalidImage: "कृपया सही इमेज फाइल चुनें।",
    tooLarge: "इमेज 10 MB से छोटी होनी चाहिए।",
    modelMissing: "बैकएंड या प्रशिक्षित मॉडल उपलब्ध नहीं है। बैकएंड शुरू करें और मॉडल फाइलें जाँचें।",
    scanError: "इस इमेज का विश्लेषण नहीं हो सका। कृपया दूसरी साफ फोटो आजमाएँ।",
    lowConfidence: "मॉडल स्कोर विश्वास सीमा से कम है। इस परिणाम को अनिश्चित मानें।",
    unknown: "इस मॉडल श्रेणी के लिए देखभाल की जानकारी उपलब्ध नहीं है।",
    scanComplete: "विश्लेषण पूरा हुआ। नीचे रिपोर्ट देखें।",
    scanToast: "पत्ती का विश्लेषण पूरा हुआ।",
    noHistory: "हटाने के लिए स्कैन इतिहास नहीं है।",
    historyCleared: "स्कैन इतिहास हटा दिया गया।",
    noGuidance: "इस मॉडल श्रेणी के लिए देखभाल की जानकारी नहीं मिली।"
  }
};

let selectedFile = null;
let currentLanguage = "en";
let toastTimer = null;
let modelReady = false;
let lastResult = null;
let currentGuidance = null;
let isAnalyzing = false;

const imageUpload = document.getElementById("imageUpload");
const chooseImage = document.getElementById("chooseImage");
const dropArea = document.getElementById("dropArea");
const preview = document.getElementById("preview");
const uploadContent = document.getElementById("uploadContent");
const removeImage = document.getElementById("removeImage");
const predictButton = document.getElementById("predictButton");
const inputMessage = document.getElementById("inputMessage");
const modelStatus = document.getElementById("modelStatus");
const modelStatusText = document.getElementById("modelStatusText");
const systemStatusText = document.getElementById("systemStatusText");
const emptyResult = document.getElementById("emptyResult");
const resultContent = document.getElementById("resultContent");
const diseaseName = document.getElementById("diseaseName");
const resultDescription = document.getElementById("resultDescription");
const resultBadge = document.getElementById("resultBadge");
const confidenceText = document.getElementById("confidenceText");
const confidenceBar = document.getElementById("confidenceBar");
const topPredictions = document.getElementById("topPredictions");
const reportNote = document.getElementById("reportNote");
const actionPlanSection = document.getElementById("actionPlanSection");
const symptomsText = document.getElementById("symptomsText");
const treatmentText = document.getElementById("treatmentText");
const preventionText = document.getElementById("preventionText");
const historyList = document.getElementById("historyList");
const historyCount = document.getElementById("historyCount");
const clearHistoryButton = document.getElementById("clearHistory");
const languageToggle = document.getElementById("languageToggle");
const toast = document.getElementById("toast");

function t(key) {
  return uiText[currentLanguage][key] || uiText.en[key] || key;
}

function showToast(message) {
  toast.textContent = message;
  toast.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toast.classList.remove("show"), 2800);
}

function setInputMessage(message, isError = false) {
  inputMessage.textContent = message;
  inputMessage.style.color = isError ? "#ff8a80" : "";
}

function setModelStatus(status) {
  modelStatus.classList.toggle("error", status === "error");
  modelStatusText.textContent = t(
    status === "ready" ? "modelReady" : status === "error" ? "modelError" : "modelLoading"
  );
  systemStatusText.textContent =
    status === "ready" ? "MODEL READY" : status === "error" ? "MODEL OFFLINE" : "CHECKING MODEL";
}

function safeReadHistory() {
  try {
    const saved = JSON.parse(localStorage.getItem(HISTORY_KEY) || "[]");
    return Array.isArray(saved) ? saved : [];
  } catch (error) {
    console.warn("Could not read scan history:", error);
    return [];
  }
}

async function loadModel() {
  setModelStatus("loading");
  try {
    const response = await fetch(`${BACKEND_URL}/api/health`);
    const data = await response.json();
    if (!response.ok || !data.model_ready) {
      throw new Error(data.message || "The backend has no trained model.");
    }

    modelReady = true;
    document.getElementById("modelClassCount").textContent = data.classes;
    setModelStatus("ready");
    predictButton.disabled = !selectedFile;
    setInputMessage(t("select"));
  } catch (error) {
    console.error("Backend/model connection error:", error);
    modelReady = false;
    setModelStatus("error");
    setInputMessage(
      error instanceof TypeError ? t("modelMissing") : (error.message || t("modelMissing")),
      true
    );
  }
}

function openFilePicker() {
  imageUpload.click();
}

chooseImage.addEventListener("click", openFilePicker);
uploadContent.addEventListener("click", event => {
  if (event.target !== chooseImage) openFilePicker();
});

imageUpload.addEventListener("change", event => {
  const file = event.target.files && event.target.files[0];
  if (file) handleFile(file);
  imageUpload.value = "";
});

function handleFile(file) {
  if (!file || !file.type.startsWith("image/")) {
    setInputMessage(t("invalidImage"), true);
    showToast(t("invalidImage"));
    return;
  }
  if (file.size > MAX_FILE_SIZE) {
    setInputMessage(t("tooLarge"), true);
    showToast(t("tooLarge"));
    return;
  }

  selectedFile = file;
  const reader = new FileReader();
  reader.onload = event => {
    preview.onload = () => {
      preview.hidden = false;
      uploadContent.hidden = true;
      removeImage.hidden = false;
      predictButton.disabled = !modelReady;
      setInputMessage(modelReady ? "Image ready. Start your AI scan." : t("modelLoading"));
    };
    preview.onerror = () => {
      resetImage();
      setInputMessage(t("invalidImage"), true);
    };
    preview.src = event.target.result;
  };
  reader.onerror = () => setInputMessage(t("invalidImage"), true);
  reader.readAsDataURL(file);
}

["dragenter", "dragover"].forEach(eventName => {
  dropArea.addEventListener(eventName, event => {
    event.preventDefault();
    dropArea.classList.add("drag-over");
  });
});

["dragleave", "drop"].forEach(eventName => {
  dropArea.addEventListener(eventName, event => {
    event.preventDefault();
    dropArea.classList.remove("drag-over");
  });
});

dropArea.addEventListener("drop", event => {
  const file = event.dataTransfer.files[0];
  if (file) handleFile(file);
});

removeImage.addEventListener("click", event => {
  event.stopPropagation();
  resetImage();
});

function resetImage() {
  selectedFile = null;
  preview.removeAttribute("src");
  preview.hidden = true;
  uploadContent.hidden = false;
  removeImage.hidden = true;
  predictButton.disabled = true;
  setInputMessage(t("select"));
}

predictButton.addEventListener("click", runPrediction);

async function runPrediction() {
  if (isAnalyzing) return;
  if (!modelReady) {
    showToast(t("modelMissing"));
    return;
  }
  if (!selectedFile) {
    setInputMessage(t("invalidImage"), true);
    return;
  }

  isAnalyzing = true;
  predictButton.disabled = true;
  predictButton.querySelector("span:first-child").textContent = t("analyzing");
  setInputMessage(t("analyzing"));
  dropArea.classList.add("scanning");

  try {
    const formData = new FormData();
    formData.append("image", selectedFile);
    formData.append("language", currentLanguage);
    const response = await fetch(`${BACKEND_URL}/api/predict`, {
      method: "POST",
      body: formData
    });
    const data = await response.json();
    if (!response.ok || !data.success) {
      throw new Error(data.message || t("scanError"));
    }
    if (!Array.isArray(data.predictions) || data.predictions.length === 0) {
      throw new Error("The model returned no predictions.");
    }

    lastResult = data;
    currentGuidance = data.guidance;
    displayResult(true);
    setInputMessage(t("scanComplete"));
    showToast(t("scanToast"));

    const autoSpeakToggle = document.getElementById("autoSpeakToggle");
    if (autoSpeakToggle && autoSpeakToggle.checked) {
      setTimeout(readAIReport, 500);
    }
  } catch (error) {
    console.error("Prediction error:", error);
    const message = error instanceof TypeError ? t("modelMissing") : (error.message || t("scanError"));
    setInputMessage(message, true);
    showToast(message);
  } finally {
    isAnalyzing = false;
    dropArea.classList.remove("scanning");
    predictButton.disabled = !modelReady || !selectedFile;
    predictButton.querySelector("span:first-child").textContent = t("analyze");
  }
}

function displayResult(saveToHistory = false) {
  if (!lastResult || !lastResult.predictions.length) return;

  const best = lastResult.predictions[0];
  const score = Math.max(0, Math.min(1, best.confidence));
  const percent = Math.round(score * 100);
  const guidance = currentGuidance;
  const isHealthy = guidance?.type === "Healthy" || best.class_name.toLowerCase().includes("healthy");

  emptyResult.hidden = true;
  resultContent.hidden = false;
  actionPlanSection.hidden = !guidance || score < CONFIDENCE_THRESHOLD;
  diseaseName.textContent = guidance?.disease || best.class_name;
  resultDescription.textContent = guidance
    ? [guidance.type, guidance.cause && `Cause: ${guidance.cause}`].filter(Boolean).join(" · ")
    : t("unknown");
  confidenceText.textContent = `${percent}%`;
  confidenceBar.style.width = "0%";
  requestAnimationFrame(() => {
    confidenceBar.style.width = `${percent}%`;
  });

  resultBadge.textContent = score < CONFIDENCE_THRESHOLD
    ? t("uncertain")
    : isHealthy
      ? t("healthy")
      : t("high");
  symptomsText.textContent = formatGuidance(guidance?.symptoms);
  treatmentText.textContent = formatGuidance(guidance?.treatment);
  preventionText.textContent = formatGuidance(guidance?.prevention);
  reportNote.textContent = score < CONFIDENCE_THRESHOLD
    ? t("lowConfidence")
    : guidance ? (lastResult.disclaimer || "") : t("noGuidance");

  renderTopPredictions(lastResult.predictions);
  if (saveToHistory) saveHistory(best.class_name, percent);
}

function formatGuidance(value) {
  return Array.isArray(value) ? value.join(" • ") : (value || "");
}

function renderTopPredictions(predictions) {
  topPredictions.replaceChildren();
  predictions.slice(0, 3).forEach(prediction => {
    const row = document.createElement("div");
    row.className = "prediction-row";
    const name = document.createElement("span");
    name.className = "prediction-name";
    name.textContent = prediction.class_name;
    const value = document.createElement("span");
    value.className = "prediction-value";
    value.textContent = `${Math.round(prediction.confidence * 100)}%`;
    const track = document.createElement("div");
    track.className = "prediction-mini-track";
    const fill = document.createElement("div");
    fill.className = "prediction-mini-fill";
    fill.style.width = `${Math.max(0, Math.min(100, prediction.confidence * 100))}%`;
    track.appendChild(fill);
    row.append(name, value, track);
    topPredictions.appendChild(row);
  });
}

function saveHistory(className, score) {
  const history = safeReadHistory();
  history.unshift({
    id: Date.now(),
    className,
    score,
    date: new Date().toLocaleString()
  });
  try {
    localStorage.setItem(HISTORY_KEY, JSON.stringify(history.slice(0, 20)));
  } catch (error) {
    console.warn("Could not save scan history:", error);
    showToast("Scan complete, but browser storage is unavailable.");
  }
  renderHistory();
}

function renderHistory() {
  const history = safeReadHistory();
  historyCount.textContent = `${history.length} ${t("records")}`;
  historyList.replaceChildren();
  if (!history.length) {
    const empty = document.createElement("div");
    empty.className = "history-empty";
    empty.textContent = t("historyEmpty");
    historyList.appendChild(empty);
    return;
  }

  history.forEach(item => {
    const row = document.createElement("div");
    row.className = "history-item";
    const details = document.createElement("div");
    const name = document.createElement("div");
    name.className = "history-name";
    name.textContent = item.className;
    const date = document.createElement("div");
    date.className = "history-date";
    date.textContent = item.date;
    details.append(name, date);
    const score = document.createElement("div");
    score.className = "history-score";
    score.textContent = `${item.score}%`;
    const chip = document.createElement("span");
    chip.className = "history-chip";
    chip.textContent = "AI SCAN";
    row.append(details, score, chip);
    historyList.appendChild(row);
  });
}

clearHistoryButton.addEventListener("click", () => {
  if (!safeReadHistory().length) {
    showToast(t("noHistory"));
    return;
  }
  if (!confirm(t("clearConfirm"))) return;
  localStorage.removeItem(HISTORY_KEY);
  renderHistory();
  showToast(t("historyCleared"));
});

languageToggle.addEventListener("click", () => {
  currentLanguage = currentLanguage === "en" ? "hi" : "en";
  updateLanguage();
});

async function updateLanguage() {
  languageToggle.textContent = currentLanguage === "en" ? "EN / HI" : "HI / EN";
  chooseImage.textContent = t("choose");
  predictButton.querySelector("span:first-child").textContent = t("analyze");
  setModelStatus(modelReady ? "ready" : "error");
  renderHistory();

  if (lastResult) {
    try {
      const response = await fetch(`${BACKEND_URL}/api/guidance`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          predicted_class: lastResult.predicted_class,
          confidence: lastResult.confidence,
          language: currentLanguage
        })
      });
      const data = await response.json();
      if (!response.ok || !data.success) {
        throw new Error(data.message || t("noGuidance"));
      }
      currentGuidance = data.guidance;
      lastResult.disclaimer = data.disclaimer || lastResult.disclaimer;
    } catch (error) {
      console.error("Could not update report language:", error);
      currentGuidance = null;
      showToast(error.message || t("noGuidance"));
    }
    displayResult(false);
  }
}

renderHistory();
loadModel();

const voiceButton = document.getElementById("voiceButton");
const voiceButtonText = document.getElementById("voiceButtonText");
const voiceStatus = document.getElementById("voiceStatus");
const micIcon = document.getElementById("micIcon");
const speakResultButton = document.getElementById("speakResultButton");
const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
let recognition = null;
let isListening = false;

function setVoiceStatus(message) {
  voiceStatus.textContent = message;
}

function speakText(text) {
  if (!("speechSynthesis" in window)) {
    setVoiceStatus("Speech output is not supported in this browser.");
    return;
  }
  window.speechSynthesis.cancel();
  const utterance = new SpeechSynthesisUtterance(text);
  utterance.lang = currentLanguage === "hi" ? "hi-IN" : "en-IN";
  utterance.rate = 0.9;
  utterance.pitch = 1;
  utterance.onstart = () => setVoiceStatus("CropCare AI is speaking...");
  utterance.onend = () => setVoiceStatus("Voice assistant ready.");
  utterance.onerror = () => setVoiceStatus("Could not play voice output.");
  window.speechSynthesis.speak(utterance);
}

function stopListening() {
  if (recognition && isListening) recognition.stop();
}

function startListening() {
  if (!SpeechRecognition) {
    setVoiceStatus("Voice input is not supported here. Try Chrome or Edge.");
    return;
  }
  if (isListening) {
    stopListening();
    return;
  }

  recognition = new SpeechRecognition();
  recognition.lang = currentLanguage === "hi" ? "hi-IN" : "en-IN";
  recognition.continuous = false;
  recognition.interimResults = false;
  recognition.maxAlternatives = 1;
  recognition.onstart = () => {
    isListening = true;
    voiceButton.classList.add("listening");
    voiceButtonText.textContent = "Stop Listening";
    micIcon.textContent = "🔴";
    setVoiceStatus(currentLanguage === "hi" ? "सुन रहा हूँ... अब बोलें" : "Listening... Speak now");
  };
  recognition.onresult = event => {
    const command = event.results[0][0].transcript.toLowerCase().trim();
    setVoiceStatus(`You said: ${command}`);
    processVoiceCommand(command);
  };
  recognition.onerror = event => {
    console.error("Voice recognition error:", event.error);
    setVoiceStatus(event.error === "not-allowed"
      ? "Microphone permission denied. Allow microphone access."
      : "Could not recognize your voice. Please try again.");
  };
  recognition.onend = () => {
    isListening = false;
    voiceButton.classList.remove("listening");
    voiceButtonText.textContent = "Start Listening";
    micIcon.textContent = "🎤";
  };
  try {
    recognition.start();
  } catch (error) {
    setVoiceStatus("Voice recognition could not start. Try again.");
  }
}

function processVoiceCommand(command) {
  if (command.includes("hindi") || command.includes("हिंदी")) {
    if (currentLanguage !== "hi") {
      currentLanguage = "hi";
      updateLanguage();
    }
    speakText("भाषा हिंदी में बदल दी गई है।");
    return;
  }
  if (command.includes("english") || command.includes("अंग्रेज़ी")) {
    if (currentLanguage !== "en") {
      currentLanguage = "en";
      updateLanguage();
    }
    speakText("Language changed to English.");
    return;
  }
  if (
    command.includes("analyze") || command.includes("scan") ||
    command.includes("check leaf") || command.includes("जांच") ||
    command.includes("स्कैन")
  ) {
    if (!selectedFile) {
      speakText(currentLanguage === "hi"
        ? "कृपया पहले पत्ती की फोटो अपलोड करें।"
        : "Please upload a leaf photo first.");
      return;
    }
    if (!modelReady) {
      speakText("The AI model is not connected. Please start the backend.");
      return;
    }
    runPrediction();
    speakText(currentLanguage === "hi"
      ? "पत्ती की जाँच शुरू की जा रही है।"
      : "Starting leaf analysis.");
    return;
  }
  if (
    command.includes("read report") || command.includes("speak result") ||
    command.includes("result") || command.includes("परिणाम")
  ) {
    readAIReport();
    return;
  }
  if (
    command.includes("history") || command.includes("previous scan") ||
    command.includes("इतिहास")
  ) {
    document.getElementById("history").scrollIntoView({ behavior: "smooth" });
    speakText(currentLanguage === "hi"
      ? "आपकी स्कैन हिस्ट्री दिखाई जा रही है।"
      : "Here is your scan history.");
    return;
  }
  if (
    command.includes("reset") || command.includes("clear image") ||
    command.includes("रीसेट")
  ) {
    resetImage();
    speakText(currentLanguage === "hi" ? "फोटो हटा दी गई है।" : "Image has been cleared.");
    return;
  }
  speakText(currentLanguage === "hi"
    ? "माफ कीजिए, मैं यह कमांड नहीं समझ पाया।"
    : "Sorry, I did not understand that command.");
}

function readAIReport() {
  if (!lastResult) {
    speakText(currentLanguage === "hi" ? "पहले पत्ती का स्कैन करें।" : "Please scan a leaf first.");
    return;
  }
  const best = lastResult.predictions[0];
  const score = Math.round(best.confidence * 100);
  const guidance = currentGuidance;
  const report = [
    guidance?.disease || best.class_name,
    currentLanguage === "hi" ? `मॉडल स्कोर ${score} प्रतिशत।` : `Model score ${score} percent.`,
    guidance && (currentLanguage === "hi" ? "लक्षण।" : "Possible symptoms."),
    guidance && formatGuidance(guidance.symptoms),
    guidance && (currentLanguage === "hi" ? "देखभाल।" : "Care guidance."),
    guidance && formatGuidance(guidance.treatment),
    guidance && (currentLanguage === "hi" ? "बचाव।" : "Prevention."),
    guidance && formatGuidance(guidance.prevention),
    score < CONFIDENCE_THRESHOLD && t("lowConfidence")
  ].filter(Boolean).join(" ");
  speakText(report);
}

voiceButton.addEventListener("click", startListening);
speakResultButton.addEventListener("click", readAIReport);
languageToggle.addEventListener("click", () => {
  if ("speechSynthesis" in window) window.speechSynthesis.cancel();
});
