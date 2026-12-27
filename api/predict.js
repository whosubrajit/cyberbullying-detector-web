// Vercel Serverless Function: POST /api/predict
// Proxies tweet text to your live fine-tuned BERT-base model hosted on either:
//   1. HF_SPACE_API_URL (e.g., https://<user>-cyberbullying-bert.hf.space) — recommended
//   2. HF_MODEL_ID + HF_TOKEN (Hugging Face Inference API directly from your Hub repo)

const CLASSES = [
  "age",
  "ethnicity",
  "gender",
  "not_cyberbullying",
  "other_cyberbullying",
  "religion"
];

const ID_TO_LABEL = {
  LABEL_0: "age",
  LABEL_1: "ethnicity",
  LABEL_2: "gender",
  LABEL_3: "not_cyberbullying",
  LABEL_4: "other_cyberbullying",
  LABEL_5: "religion"
};

function decodeHtmlEntities(str) {
  const named = {
    "&amp;": "&",
    "&lt;": "<",
    "&gt;": ">",
    "&quot;": '"',
    "&#39;": "'",
    "&apos;": "'"
  };
  return str
    .replace(/&(?:amp|lt|gt|quot|#39|apos);/g, (m) => named[m] || m)
    .replace(/&#(\d+);/g, (_, dec) => String.fromCodePoint(Number(dec)))
    .replace(/&#x([0-9a-fA-F]+);/g, (_, hex) => String.fromCodePoint(parseInt(hex, 16)));
}

// Mirrors normalize_tweet() from Cell 25 of merged_cyberbullying_2.ipynb
function normalizeTweetJS(text) {
  if (typeof text !== "string") return "";
  let t = decodeHtmlEntities(text);

  // Strip retweet markers
  t = t.replace(/\bRT\s+@\w+:?\s*/g, "");
  t = t.replace(/\bRT\b/g, "");

  // Replace URLs and @mentions
  t = t.replace(/https?:\/\/\S+|www\.\S+/g, " <url> ");
  t = t.replace(/@\w+/g, " <user> ");

  // Split camelCase hashtags and strip '#'
  t = t.replace(/#(\w+)/g, (_, tag) => " " + tag.replace(/([a-z])([A-Z])/g, "$1 $2") + " ");

  // Lowercase
  t = t.toLowerCase();

  // Map common text emoticons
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

  // Collapse elongated characters (3+ repeats -> 2 repeats)
  t = t.replace(/(.)\1{2,}/g, "$1$1");

  // Collapse whitespace & trim
  return t.replace(/\s+/g, " ").trim();
}

module.exports = async function handler(req, res) {
  res.setHeader("Access-Control-Allow-Origin", "*");
  res.setHeader("Access-Control-Allow-Methods", "POST, OPTIONS");
  res.setHeader("Access-Control-Allow-Headers", "Content-Type");

  if (req.method === "OPTIONS") {
    return res.status(200).end();
  }
  if (req.method !== "POST") {
    return res.status(405).json({ error: "Method not allowed. Use POST." });
  }

  let body = req.body;
  if (typeof body === "string") {
    try {
      body = JSON.parse(body);
    } catch {
      return res.status(400).json({ error: "Invalid JSON payload." });
    }
  }

  const text = (body && typeof body.text === "string" ? body.text : "").trim();
  if (!text) {
    return res.status(400).json({ error: "Please enter a tweet or text to classify." });
  }
  if (text.length > 2000) {
    return res.status(400).json({ error: "Input text exceeds the 2,000-character limit." });
  }

  const spaceUrl = (process.env.HF_SPACE_API_URL || "").trim().replace(/\/+$/, "");
  const hfModelId = (process.env.HF_MODEL_ID || "").trim();
  const hfToken = (process.env.HF_TOKEN || "").trim();

  // Mode 1: Dedicated Hugging Face Space (FastAPI running exact Python normalize_tweet + BERT-base)
  if (spaceUrl) {
    try {
      const headers = { "Content-Type": "application/json" };
      if (hfToken) headers["Authorization"] = `Bearer ${hfToken}`;

      const upstream = await fetch(`${spaceUrl}/predict`, {
        method: "POST",
        headers,
        body: JSON.stringify({ text })
      });

      const data = await upstream.json();
      if (!upstream.ok) {
        return res.status(upstream.status).json({
          error: data.detail || data.error || "Upstream BERT-base Space returned an error."
        });
      }

      return res.status(200).json({
        source: "hf_space",
        input_text: text,
        normalized_text: data.normalized_text ?? normalizeTweetJS(text),
        prediction: data.prediction,
        confidence: data.confidence,
        probabilities: data.probabilities,
        latency_ms: data.latency_ms ?? null
      });
    } catch (err) {
      return res.status(502).json({
        error: `Could not reach Hugging Face Space at ${spaceUrl}: ${err.message}`
      });
    }
  }

  // Mode 2: Direct Hugging Face Inference API (router.huggingface.co)
  if (hfModelId && hfToken) {
    const cleaned = normalizeTweetJS(text);
    const t0 = Date.now();
    try {
      const upstream = await fetch(
        `https://router.huggingface.co/hf-inference/models/${hfModelId}`,
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            Authorization: `Bearer ${hfToken}`
          },
          body: JSON.stringify({ inputs: cleaned })
        }
      );

      const raw = await upstream.json();
      if (!upstream.ok) {
        const msg = raw.error || "Hugging Face Inference API error.";
        return res.status(upstream.status).json({ error: msg });
      }

      // HF text-classification returns [[{label, score}, ...]] or [{label, score}, ...]
      const items = Array.isArray(raw[0]) ? raw[0] : raw;
      const probabilities = {};
      for (const cls of CLASSES) probabilities[cls] = 0;

      for (const item of items) {
        const mapped = ID_TO_LABEL[item.label] || item.label;
        if (mapped in probabilities) {
          probabilities[mapped] = Number(item.score.toFixed(4));
        }
      }

      let bestLabel = CLASSES[0];
      let bestScore = -1;
      for (const [cls, score] of Object.entries(probabilities)) {
        if (score > bestScore) {
          bestScore = score;
          bestLabel = cls;
        }
      }

      return res.status(200).json({
        source: "hf_inference",
        input_text: text,
        normalized_text: cleaned,
        prediction: bestLabel,
        confidence: bestScore,
        probabilities,
        latency_ms: Date.now() - t0
      });
    } catch (err) {
      return res.status(502).json({
        error: `Hugging Face Inference API request failed: ${err.message}`
      });
    }
  }

  // Mode 3: Backend env vars not set yet — return clean 503 with setup instructions
  return res.status(503).json({
    error: "BERT-base backend is not connected yet.",
    setup_required: true,
    normalized_text: normalizeTweetJS(text),
    instructions:
      "Export /kaggle/working/best_model to Hugging Face Hub (see kaggle_upload_to_hf.py), deploy hf-space/ to a free Hugging Face Space, and set HF_SPACE_API_URL (or HF_MODEL_ID + HF_TOKEN) in your Vercel Environment Variables."
  });
};
