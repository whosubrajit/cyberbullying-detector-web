const CLASS_META = {
  not_cyberbullying: {
    label: "Not Cyberbullying",
    color: "#22c55e",
    bg: "rgba(34, 197, 94, 0.16)",
    desc: "Benign conversation or non-abusive mention without targeted harassment."
  },
  age: {
    label: "Age",
    color: "#f59e0b",
    bg: "rgba(245, 158, 11, 0.18)",
    desc: "Harassment or bullying related to age or school-age targeting."
  },
  ethnicity: {
    label: "Ethnicity",
    color: "#ef4444",
    bg: "rgba(239, 68, 68, 0.18)",
    desc: "Abusive language targeting race, nationality, or ethnic background."
  },
  gender: {
    label: "Gender",
    color: "#ec4899",
    bg: "rgba(236, 72, 153, 0.18)",
    desc: "Harassment, sexist tropes, or slurs targeting gender or sexual orientation."
  },
  religion: {
    label: "Religion",
    color: "#a855f7",
    bg: "rgba(168, 85, 247, 0.18)",
    desc: "Harassment or derogatory remarks targeting religious groups or beliefs."
  },
  other_cyberbullying: {
    label: "Other Cyberbullying",
    color: "#38bdf8",
    bg: "rgba(56, 189, 248, 0.18)",
    desc: "General insults, mockery, or harassment outside the four topical groups."
  }
};

const BERT_PER_CLASS_F1 = [
  { cls: "age", f1: 0.9827 },
  { cls: "ethnicity", f1: 0.9798 },
  { cls: "religion", f1: 0.9631 },
  { cls: "gender", f1: 0.9049 },
  { cls: "other_cyberbullying", f1: 0.7743 },
  { cls: "not_cyberbullying", f1: 0.7426 }
];

const MODEL_LEADERBOARD = [
  { name: "BERT-base (Contextual)", f1: "0.8912", top: true },
  { name: "RoBERTa-base (Contextual)", f1: "0.8828" },
  { name: "Bi-GRU (GloVe FT)", f1: "0.8716" },
  { name: "LSTM (GloVe FT)", f1: "0.8700" },
  { name: "Logistic Regression (TF-IDF)", f1: "0.8562" },
  { name: "Naive Bayes (TF-IDF)", f1: "0.7918" }
];

const tweetInput = document.getElementById("tweetInput");
const charCount = document.getElementById("charCount");
const normOutput = document.getElementById("normOutput");
const predictForm = document.getElementById("predictForm");
const submitBtn = document.getElementById("submitBtn");
const btnLabel = document.getElementById("btnLabel");
const btnSpinner = document.getElementById("btnSpinner");
const clearBtn = document.getElementById("clearBtn");
const alertBox = document.getElementById("alertBox");
const alertTitle = document.getElementById("alertTitle");
const alertBody = document.getElementById("alertBody");
const setupSteps = document.getElementById("setupSteps");
const resultPanel = document.getElementById("resultPanel");
const predBadge = document.getElementById("predBadge");
const predConfidence = document.getElementById("predConfidence");
const predDesc = document.getElementById("predDesc");
const latencyTag = document.getElementById("latencyTag");
const sourceTag = document.getElementById("sourceTag");
const probList = document.getElementById("probList");
const statusPill = document.getElementById("statusPill");
const statusText = document.getElementById("statusText");
const historyEmpty = document.getElementById("historyEmpty");
const historyList = document.getElementById("historyList");
const clearHistoryBtn = document.getElementById("clearHistoryBtn");

let historyItems = [];

// Client-side preview matching normalize_tweet() from Cell 25 of merged_cyberbullying_2.ipynb
function previewNormalizeTweet(text) {
  if (!text) return "";
  const parser = new DOMParser();
  let t = parser.parseFromString(text, "text/html").documentElement.textContent || text;

  t = t.replace(/\bRT\s+@\w+:?\s*/g, "");
  t = t.replace(/\bRT\b/g, "");
  t = t.replace(/https?:\/\/\S+|www\.\S+/g, " <url> ");
  t = t.replace(/@\w+/g, " <user> ");
  t = t.replace(/#(\w+)/g, (_, tag) => " " + tag.replace(/([a-z])([A-Z])/g, "$1 $2") + " ");
  t = t.toLowerCase();

  const emoticons = [
    [":)", "emoticon_smile"],
    [":-)", "emoticon_smile"],
    [":d", "emoticon_laugh"],
    [":-d", "emoticon_laugh"],
    [":(", "emoticon_sad"],
    [":-(", "emoticon_sad"],
    [":p", "emoticon_tongue"],
    [":-p", "emoticon_tongue"],
    [";)", "emoticon_wink"],
    [";-)", "emoticon_wink"],
    [":/", "emoticon_skeptical"],
    [":\\", "emoticon_skeptical"],
    [":|", "emoticon_neutral"],
    ["<3", "emoticon_heart"]
  ];
  for (const [em, token] of emoticons) {
    const escaped = em.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    t = t.replace(new RegExp(`(?<!\\w)${escaped}(?!\\w)`, "g"), ` ${token} `);
  }

  t = t.replace(/(.)\1{2,}/g, "$1$1");
  return t.replace(/\s+/g, " ").trim();
}

function updateInputPreview() {
  const val = tweetInput.value;
  charCount.textContent = `${val.length} / 2000 chars`;
  const norm = previewNormalizeTweet(val);
  normOutput.textContent = norm || "Start typing to preview the normalized text sent to BERT-base...";
}

function renderBenchmarks() {
  const perClassEl = document.getElementById("perClassBars");
  perClassEl.innerHTML = BERT_PER_CLASS_F1.map(({ cls, f1 }) => {
    const meta = CLASS_META[cls];
    return `
      <div class="mini-bar-row">
        <span class="prob-name">${cls}</span>
        <div class="prob-track">
          <div class="prob-fill" style="width:${(f1 * 100).toFixed(1)}%; background:${meta.color}"></div>
        </div>
        <span class="prob-val">${f1.toFixed(4)}</span>
      </div>
    `;
  }).join("");

  const lbEl = document.getElementById("miniLeaderboard");
  lbEl.innerHTML = MODEL_LEADERBOARD.map(
    (m) => `
      <div class="lb-row ${m.top ? "top" : ""}">
        <span>${m.name}</span>
        <span class="lb-score">${m.f1}</span>
      </div>
    `
  ).join("");
}

async function checkHealth() {
  try {
    const res = await fetch("/api/health");
    const data = await res.json();
    if (data.connected) {
      statusPill.classList.add("connected");
      statusText.textContent = `Live · ${data.backend}`;
    } else {
      statusPill.classList.remove("connected");
      statusText.textContent = "Backend not linked yet";
    }
  } catch {
    statusText.textContent = "API status unavailable";
  }
}

function showAlert(title, message, isError = false, showSetup = false) {
  alertTitle.textContent = title;
  alertBody.textContent = message;
  alertBox.classList.toggle("error", isError);
  setupSteps.classList.toggle("hidden", !showSetup);
  alertBox.classList.remove("hidden");
}

function hideAlert() {
  alertBox.classList.add("hidden");
}

function renderResult(data) {
  const meta = CLASS_META[data.prediction] || {
    label: data.prediction,
    color: "#4f8cff",
    bg: "rgba(79, 140, 255, 0.16)",
    desc: ""
  };

  predBadge.textContent = meta.label;
  predBadge.style.color = meta.color;
  predBadge.style.background = meta.bg;
  predBadge.style.border = `1px solid ${meta.color}55`;

  predConfidence.textContent = `${(data.confidence * 100).toFixed(2)}% confidence`;
  predDesc.textContent = meta.desc;
  latencyTag.textContent = data.latency_ms != null ? `${data.latency_ms} ms` : "BERT-base";
  sourceTag.textContent = data.source === "hf_space" ? "HF Space · BERT-base" : "HF API · BERT-base";

  if (data.normalized_text) {
    normOutput.textContent = data.normalized_text;
  }

  const sorted = Object.entries(data.probabilities || {}).sort((a, b) => b[1] - a[1]);
  probList.innerHTML = sorted
    .map(([cls, prob]) => {
      const m = CLASS_META[cls] || { color: "#4f8cff" };
      const pct = Math.max(0, Math.min(100, prob * 100));
      return `
        <div class="prob-row">
          <span class="prob-name">${cls}</span>
          <div class="prob-track">
            <div class="prob-fill" style="width:${pct.toFixed(2)}%; background:${m.color}"></div>
          </div>
          <span class="prob-val">${pct.toFixed(2)}%</span>
        </div>
      `;
    })
    .join("");

  resultPanel.classList.remove("hidden");
}

function addToHistory(text, data) {
  historyItems.unshift({
    text,
    prediction: data.prediction,
    confidence: data.confidence
  });
  historyItems = historyItems.slice(0, 10);
  renderHistory();
}

function renderHistory() {
  if (!historyItems.length) {
    historyEmpty.classList.remove("hidden");
    historyList.classList.add("hidden");
    clearHistoryBtn.classList.add("hidden");
    return;
  }
  historyEmpty.classList.add("hidden");
  historyList.classList.remove("hidden");
  clearHistoryBtn.classList.remove("hidden");

  historyList.innerHTML = historyItems
    .map((item, idx) => {
      const m = CLASS_META[item.prediction] || { label: item.prediction, color: "#4f8cff", bg: "rgba(79,140,255,0.16)" };
      return `
        <li class="history-item" data-idx="${idx}">
          <div class="history-top">
            <span class="history-badge" style="color:${m.color}; background:${m.bg}">${m.label}</span>
            <span class="history-conf">${(item.confidence * 100).toFixed(1)}%</span>
          </div>
          <p class="history-text"></p>
        </li>
      `;
    })
    .join("");

  // Set textContent safely (avoid HTML injection)
  historyList.querySelectorAll(".history-text").forEach((el, i) => {
    el.textContent = historyItems[i].text;
  });
}

async function runPrediction() {
  const text = tweetInput.value.trim();
  if (!text) return;

  hideAlert();
  submitBtn.disabled = true;
  btnLabel.textContent = "Classifying...";
  btnSpinner.classList.remove("hidden");

  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text })
    });
    const data = await res.json();

    if (!res.ok) {
      resultPanel.classList.add("hidden");
      if (data.setup_required) {
        showAlert("Connect Your Fine-Tuned BERT-base Backend", data.instructions || data.error, false, true);
      } else {
        showAlert("Prediction Error", data.error || "Request failed.", true, false);
      }
      return;
    }

    renderResult(data);
    addToHistory(text, data);
  } catch (err) {
    resultPanel.classList.add("hidden");
    showAlert("Network Error", `Could not reach /api/predict: ${err.message}`, true, false);
  } finally {
    submitBtn.disabled = false;
    btnLabel.textContent = "Classify Tweet";
    btnSpinner.classList.add("hidden");
  }
}

predictForm.addEventListener("submit", (e) => {
  e.preventDefault();
  runPrediction();
});

tweetInput.addEventListener("input", updateInputPreview);
tweetInput.addEventListener("keydown", (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
    e.preventDefault();
    runPrediction();
  }
});

clearBtn.addEventListener("click", () => {
  tweetInput.value = "";
  updateInputPreview();
  hideAlert();
  resultPanel.classList.add("hidden");
  tweetInput.focus();
});

document.querySelectorAll(".chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    tweetInput.value = chip.dataset.example || "";
    updateInputPreview();
    tweetInput.focus();
  });
});

historyList.addEventListener("click", (e) => {
  const li = e.target.closest(".history-item");
  if (!li) return;
  const item = historyItems[Number(li.dataset.idx)];
  if (item) {
    tweetInput.value = item.text;
    updateInputPreview();
    runPrediction();
  }
});

clearHistoryBtn.addEventListener("click", () => {
  historyItems = [];
  renderHistory();
});

renderBenchmarks();
updateInputPreview();
checkHealth();
