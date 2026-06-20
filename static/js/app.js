const providerSelect = document.querySelector("#llm-provider");
const processForm = document.querySelector("#process-form");
const fileInput = document.querySelector("#images");
const fileList = document.querySelector("#file-list");
const fileDrop = document.querySelector("#file-drop");
const progressBar = document.querySelector("#progress-bar");
const progressPercent = document.querySelector("#progress-percent");
const progressStatus = document.querySelector("#progress-status");

const progressSteps = [
  [0, "Waiting for input"],
  [8, "Loading image"],
  [20, "Detecting panels and text"],
  [40, "Running OCR"],
  [70, "Translating"],
  [90, "Preparing preview"],
  [100, "Complete"],
];

let selectedFiles = [];
let objectUrls = [];

function setProviderClass() {
  const provider = providerSelect ? providerSelect.value : "none";
  document.body.classList.remove("provider-none", "provider-openai", "provider-gemini", "provider-ollama");
  document.body.classList.add(`provider-${provider}`);
}

function setProgress(value, label) {
  if (!progressBar || !progressPercent || !progressStatus) return;
  progressBar.style.width = `${value}%`;
  progressPercent.textContent = `${value}%`;
  progressStatus.textContent = label;
}

function startPseudoProgress() {
  let index = 0;
  setProgress(progressSteps[0][0], progressSteps[0][1]);
  const timer = window.setInterval(() => {
    index += 1;
    if (index >= progressSteps.length - 1) {
      window.clearInterval(timer);
      return;
    }
    setProgress(progressSteps[index][0], progressSteps[index][1]);
  }, 650);
}

function renderFiles() {
  if (!fileInput || !fileList) return;
  objectUrls.forEach((url) => URL.revokeObjectURL(url));
  objectUrls = [];
  fileList.innerHTML = "";

  selectedFiles.forEach((file, index) => {
    const card = document.createElement("div");
    card.className = "file-thumb";

    const image = document.createElement("img");
    const url = URL.createObjectURL(file);
    objectUrls.push(url);
    image.src = url;
    image.alt = file.name;

    const name = document.createElement("div");
    name.className = "file-thumb-name";
    name.textContent = file.name;

    const remove = document.createElement("button");
    remove.className = "file-remove";
    remove.type = "button";
    remove.textContent = "x";
    remove.setAttribute("aria-label", `Remove ${file.name}`);
    remove.addEventListener("click", () => {
      selectedFiles.splice(index, 1);
      syncFileInput();
      renderFiles();
    });

    card.append(image, name, remove);
    fileList.appendChild(card);
  });
}

function syncFileInput() {
  if (!fileInput) return;
  const transfer = new DataTransfer();
  selectedFiles.forEach((file) => transfer.items.add(file));
  fileInput.files = transfer.files;
}

function addFiles(files) {
  const incoming = Array.from(files || []).filter((file) => file.type.startsWith("image/"));
  incoming.forEach((file) => {
    const duplicate = selectedFiles.some(
      (current) => current.name === file.name && current.size === file.size && current.lastModified === file.lastModified,
    );
    if (!duplicate) selectedFiles.push(file);
  });
  syncFileInput();
  renderFiles();
}

providerSelect?.addEventListener("change", setProviderClass);
fileInput?.addEventListener("change", () => addFiles(fileInput.files));
fileDrop?.addEventListener("dragenter", (event) => {
  event.preventDefault();
  fileDrop.classList.add("is-dragover");
});
fileDrop?.addEventListener("dragover", (event) => {
  event.preventDefault();
  fileDrop.classList.add("is-dragover");
});
fileDrop?.addEventListener("dragleave", (event) => {
  if (!fileDrop.contains(event.relatedTarget)) {
    fileDrop.classList.remove("is-dragover");
  }
});
fileDrop?.addEventListener("drop", (event) => {
  event.preventDefault();
  fileDrop.classList.remove("is-dragover");
  addFiles(event.dataTransfer.files);
});
processForm?.addEventListener("submit", () => {
  syncFileInput();
  startPseudoProgress();
});

setProviderClass();
renderFiles();


const i18n = {
  en: {
    brandCopy: "OCR, translate, edit, and preview manga pages locally.",
    input: "Input",
    dropImages: "Drop manga images here",
    chooseImages: "or click to choose JPG / PNG / WEBP files.",
    languages: "Languages",
    sourceLanguage: "Source language",
    targetLanguage: "Target language",
    llm: "LLM",
    provider: "Provider",
    apiKey: "API key",
    openaiModel: "OpenAI model",
    geminiModel: "Gemini model",
    localModel: "Local model",
    localModelHint: "Choose a model found in D:\\Ollama before translating.",
    localModelPlaceholder: "qwen3:14b or hf.co/...:Q4_K_M",
    runMangaOcr: "Run MangaOCR",
    preparedModels: "Prepared local models",
    progress: "Progress",
    waitingForInput: "Waiting for input",
    translate: "Translate",
    existingJson: "Existing JSON",
    load: "Load",
    processedPages: "Processed pages",
    resetPage: "Reset page",
    noPageLoaded: "No page loaded",
    zip: "ZIP",
    sourceTxt: "Source TXT",
    translationTxt: "Translation TXT",
    ocrEdit: "OCR / Translation / Edit",
    finalPreview: "Final Preview",
    translatedImage: "Translated Image",
    pageControls: "Page Controls",
    retranslate: "Retranslate",
    translationAdjustments: "Translation Adjustments",
    downloadFinal: "Download final",
    downloadClean: "Download clean",
    downloadDetected: "Download detected",
    detectionsJson: "detections.json",
    uploadOrLoad: "Upload a page or load an existing JSON to begin.",
    previewUnavailable: "Preview image is not available yet.",
    translatedPreviewHere: "The translated preview will appear here.",
    saveEdited: "Save edits",
    previewTypeset: "Typeset preview",
    previewClean: "Clean preview",
    previewFinal: "Final preview",
    warningNote: "Warnings appear over 80 characters.",
    batchEdit: "Batch edit",
    voiceConversion: "Voice conversion",
    speaker: "Speaker",
    color: "Color",
    clean: "Clean",
    translation: "Translation",
    edited: "Edited",
    find: "Find",
    replace: "Replace",
    applyToSpeaker: "Apply to speaker",
    personality: "Personality",
    tone: "Tone",
    attitude: "Attitude",
    voiceInstruction: "Voice instruction",
    rewriteNotes: "Rewrite notes",
    saveSpeakerSettings: "Save speaker settings",
    rewriteProvider: "Rewrite provider",
    rewriteModel: "Rewrite model",
    rewriteSpeakerLines: "Rewrite speaker lines",
    findPlaceholder: "text to replace",
    replacePlaceholder: "replacement text",
    apiKeyPlaceholder: "Only for OpenAI/Gemini",
    personalityPlaceholder: "calm, blunt, playful",
    tonePlaceholder: "polite, casual, teasing",
    attitudePlaceholder: "shy, confident, irritated",
    voiceInstructionPlaceholder: "Free-form style guide for this character",
    rewriteNotesPlaceholder: "Rules for this character voice",
  },
  ja: {
    brandCopy: "\u6f2b\u753b\u753b\u50cf\u306eOCR\u3001\u7ffb\u8a33\u3001\u7de8\u96c6\u3001\u30d7\u30ec\u30d3\u30e5\u30fc\u3092\u30ed\u30fc\u30ab\u30eb\u3067\u884c\u3044\u307e\u3059\u3002",
    input: "\u5165\u529b",
    dropImages: "\u6f2b\u753b\u753b\u50cf\u3092\u3053\u3053\u306b\u30c9\u30ed\u30c3\u30d7",
    chooseImages: "\u307e\u305f\u306f\u30af\u30ea\u30c3\u30af\u3057\u3066 JPG / PNG / WEBP \u3092\u9078\u629e",
    languages: "\u8a00\u8a9e",
    sourceLanguage: "\u5143\u8a00\u8a9e",
    targetLanguage: "\u7ffb\u8a33\u5148",
    llm: "LLM",
    provider: "\u30d7\u30ed\u30d0\u30a4\u30c0\u30fc",
    apiKey: "API\u30ad\u30fc",
    openaiModel: "OpenAI\u30e2\u30c7\u30eb",
    geminiModel: "Gemini\u30e2\u30c7\u30eb",
    localModel: "\u30ed\u30fc\u30ab\u30eb\u30e2\u30c7\u30eb",
    localModelHint: "D:\\Ollama\u3067\u898b\u3064\u304b\u3063\u305f\u30e2\u30c7\u30eb\u304b\u3089\u9078\u3093\u3067\u7ffb\u8a33\u3057\u307e\u3059\u3002",
    localModelPlaceholder: "qwen3:14b \u307e\u305f\u306f hf.co/...:Q4_K_M",
    runMangaOcr: "MangaOCR\u3092\u5b9f\u884c",
    preparedModels: "\u6e96\u5099\u6e08\u307f\u30ed\u30fc\u30ab\u30eb\u30e2\u30c7\u30eb",
    progress: "\u9032\u884c\u72b6\u6cc1",
    waitingForInput: "\u5165\u529b\u5f85\u3061",
    translate: "\u7ffb\u8a33",
    existingJson: "\u65e2\u5b58JSON",
    load: "\u8aad\u307f\u8fbc\u307f",
    processedPages: "\u51e6\u7406\u6e08\u307f\u30da\u30fc\u30b8",
    resetPage: "\u30da\u30fc\u30b8\u3092\u30ea\u30bb\u30c3\u30c8",
    noPageLoaded: "\u30da\u30fc\u30b8\u672a\u9078\u629e",
    zip: "ZIP",
    sourceTxt: "\u539f\u6587TXT",
    translationTxt: "\u7ffb\u8a33TXT",
    ocrEdit: "OCR / \u7ffb\u8a33 / \u7de8\u96c6",
    finalPreview: "\u6700\u7d42\u30d7\u30ec\u30d3\u30e5\u30fc",
    translatedImage: "\u7ffb\u8a33\u5f8c\u753b\u50cf",
    pageControls: "\u30da\u30fc\u30b8\u64cd\u4f5c",
    retranslate: "\u518d\u7ffb\u8a33",
    translationAdjustments: "\u7ffb\u8a33\u8abf\u6574",
    downloadFinal: "\u6700\u7d42\u7248\u3092\u4fdd\u5b58",
    downloadClean: "\u6587\u5b57\u6d88\u3057\u7248\u3092\u4fdd\u5b58",
    downloadDetected: "\u691c\u51fa\u753b\u50cf\u3092\u4fdd\u5b58",
    detectionsJson: "detections.json",
    uploadOrLoad: "\u753b\u50cf\u3092\u30a2\u30c3\u30d7\u30ed\u30fc\u30c9\u3059\u308b\u304b\u3001\u65e2\u5b58JSON\u3092\u8aad\u307f\u8fbc\u3093\u3067\u304f\u3060\u3055\u3044\u3002",
    previewUnavailable: "\u30d7\u30ec\u30d3\u30e5\u30fc\u753b\u50cf\u306f\u307e\u3060\u3042\u308a\u307e\u305b\u3093\u3002",
    translatedPreviewHere: "\u7ffb\u8a33\u30d7\u30ec\u30d3\u30e5\u30fc\u304c\u3053\u3053\u306b\u8868\u793a\u3055\u308c\u307e\u3059\u3002",
    saveEdited: "\u7de8\u96c6\u3092\u4fdd\u5b58",
    previewTypeset: "\u6587\u5b57\u5165\u308c\u78ba\u8a8d",
    previewClean: "\u6587\u5b57\u6d88\u3057\u78ba\u8a8d",
    previewFinal: "\u6700\u7d42\u78ba\u8a8d",
    warningNote: "80\u6587\u5b57\u3092\u8d85\u3048\u308b\u3068\u8b66\u544a\u3057\u307e\u3059\u3002",
    batchEdit: "\u4e00\u62ec\u7de8\u96c6",
    voiceConversion: "\u53e3\u8abf\u5909\u63db",
    speaker: "\u8a71\u8005",
    color: "\u8272",
    clean: "\u6574\u5f62",
    translation: "\u7ffb\u8a33",
    edited: "\u7de8\u96c6\u5f8c",
    find: "\u691c\u7d22",
    replace: "\u7f6e\u63db",
    applyToSpeaker: "\u8a71\u8005\u306b\u9069\u7528",
    personality: "\u6027\u683c",
    tone: "\u53e3\u8abf",
    attitude: "\u614b\u5ea6",
    voiceInstruction: "\u53e3\u8abf\u6307\u793a",
    rewriteNotes: "\u5909\u63db\u30e1\u30e2",
    saveSpeakerSettings: "\u8a71\u8005\u8a2d\u5b9a\u3092\u4fdd\u5b58",
    rewriteProvider: "\u5909\u63db\u30d7\u30ed\u30d0\u30a4\u30c0\u30fc",
    rewriteModel: "\u5909\u63db\u30e2\u30c7\u30eb",
    rewriteSpeakerLines: "\u8a71\u8005\u306e\u53f0\u8a5e\u3092\u5909\u63db",
    findPlaceholder: "\u7f6e\u63db\u3057\u305f\u3044\u6587\u5b57",
    replacePlaceholder: "\u7f6e\u63db\u5f8c\u306e\u6587\u5b57",
    apiKeyPlaceholder: "OpenAI/Gemini\u4f7f\u7528\u6642\u306e\u307f",
    personalityPlaceholder: "\u51b7\u9759\u3001\u3076\u3063\u304d\u3089\u307c\u3046\u3001\u904a\u3073\u597d\u304d",
    tonePlaceholder: "\u4e01\u5be7\u3001\u304f\u3060\u3051\u305f\u3001\u304b\u3089\u304b\u3046",
    attitudePlaceholder: "\u5185\u6c17\u3001\u81ea\u4fe1\u5bb6\u3001\u82db\u7acb\u3061",
    voiceInstructionPlaceholder: "\u3053\u306e\u30ad\u30e3\u30e9\u306e\u55cb\u308a\u65b9\u3092\u81ea\u7531\u306b\u6307\u5b9a",
    rewriteNotesPlaceholder: "\u3053\u306e\u30ad\u30e3\u30e9\u306e\u5909\u63db\u30eb\u30fc\u30eb",
  },
};

function applyLanguage(lang) {
  const dictionary = i18n[lang] || i18n.en;
  document.documentElement.lang = lang === "ja" ? "ja" : "en";
  document.querySelectorAll("[data-i18n]").forEach((node) => {
    const key = node.getAttribute("data-i18n");
    if (dictionary[key]) node.textContent = dictionary[key];
  });
  document.querySelectorAll("[data-i18n-placeholder]").forEach((node) => {
    const key = node.getAttribute("data-i18n-placeholder");
    if (dictionary[key]) node.setAttribute("placeholder", dictionary[key]);
  });
  document.querySelectorAll("[data-lang-choice]").forEach((button) => {
    button.classList.toggle("is-active", button.getAttribute("data-lang-choice") === lang);
  });
  window.localStorage.setItem("mangalocalizerLang", lang);
}

document.querySelectorAll("[data-lang-choice]").forEach((button) => {
  button.addEventListener("click", () => applyLanguage(button.getAttribute("data-lang-choice") || "en"));
});


function syncRetranslateForm(form) {
  const settingsForm = document.querySelector("#process-form");
  if (!settingsForm || !form) return;
  ["source_language", "target_language", "llm_provider", "openai_model", "gemini_model", "ollama_model", "api_key"].forEach((name) => {
    const source = settingsForm.querySelector(`[name="${name}"]`);
    if (!source) return;
    let target = form.querySelector(`[name="${name}"]`);
    if (!target) {
      target = document.createElement("input");
      target.type = "hidden";
      target.name = name;
      form.appendChild(target);
    }
    target.value = source.value || "";
  });
}

document.querySelectorAll(".retranslate-form").forEach((form) => {
  form.addEventListener("submit", () => syncRetranslateForm(form));
});

applyLanguage(window.localStorage.getItem("mangalocalizerLang") || "en");
