// Vercel Serverless Function: GET /api/health
// Reports whether a live BERT-base backend (Hugging Face Space or HF Inference API) is configured.

module.exports = async function handler(req, res) {
  res.setHeader("Access-Control-Allow-Origin", "*");
  res.setHeader("Cache-Control", "no-store");

  const spaceUrl = (process.env.HF_SPACE_API_URL || "").trim().replace(/\/+$/, "");
  const hfModelId = (process.env.HF_MODEL_ID || "").trim();
  const hasHfToken = Boolean((process.env.HF_TOKEN || "").trim());

  let mode = "unconfigured";
  let backendLabel = "No BERT-base backend configured yet";

  if (spaceUrl) {
    mode = "hf_space";
    backendLabel = "Hugging Face Space (FastAPI + BERT-base)";
  } else if (hfModelId && hasHfToken) {
    mode = "hf_inference";
    backendLabel = `Hugging Face Inference API (${hfModelId})`;
  }

  return res.status(200).json({
    ok: true,
    connected: mode !== "unconfigured",
    mode,
    backend: backendLabel,
    model: "bert-base-uncased (6-class fine-tuned)",
    metrics: {
      test_accuracy: 0.9029,
      test_macro_f1: 0.8912,
      test_weighted_f1: 0.9021,
      test_precision: 0.8918,
      test_recall: 0.8915
    }
  });
};
