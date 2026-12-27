# Cyberbullying Tweet Classifier — Vercel Web App + BERT-base Backend

Interactive web application deploying the best-performing model (**fine-tuned `bert-base-uncased`**, 90.29% test accuracy, 0.8912 Macro F1) from `merged_cyberbullying_2.ipynb`.

## Architecture

Why split frontend (Vercel) + model backend (Hugging Face)?
- Vercel serverless functions enforce a **250 MB unzipped size limit**, while PyTorch + Transformers + `model.safetensors` (~438 MB) is ~1.5 GB.
- Hosting the website & API proxy on **Vercel** and running `BERT-base` on a free **Hugging Face Space** (16 GB RAM, 2 vCPU) gives you a fast `*.vercel.app` URL with zero size limits and exact Python `normalize_tweet()` preprocessing.

```text
cyberbullying-detector-web/
├── public/                     # Static website served by Vercel
│   ├── index.html
│   ├── styles.css
│   └── app.js
├── api/                        # Vercel Serverless Functions
│   ├── predict.js              # POST /api/predict -> proxies to BERT-base backend
│   └── health.js               # GET /api/health
├── hf-space/                   # Free Hugging Face Space (Docker + FastAPI + BERT-base)
│   ├── app.py
│   ├── Dockerfile
│   └── requirements.txt
├── kaggle_upload_to_hf.py      # 10-line cell to push /kaggle/working/best_model to HF Hub
├── vercel.json
└── package.json
```

## 3-Step Deployment Guide

### Step 1 — Push your trained `best_model` from Kaggle to Hugging Face Hub
Because `.ipynb` files do not store trained weights, run `kaggle_upload_to_hf.py` at the bottom of your Kaggle notebook (after Cell 132 saves `/kaggle/working/best_model`). This uploads `model.safetensors`, tokenizer files, and the 6 class labels (`age`, `ethnicity`, `gender`, `not_cyberbullying`, `other_cyberbullying`, `religion`) to `https://huggingface.co/YOUR_USERNAME/cyberbullying-bert-base`.

### Step 2 — Deploy the BERT-base API on a Free Hugging Face Space (Recommended)
1. Go to [huggingface.co/new-space](https://huggingface.co/new-space), pick **Docker (Blank)**, free CPU basic hardware (16 GB RAM), and create a Space (e.g. `cyberbullying-bert`).
2. Upload the 3 files inside `hf-space/` (`app.py`, `Dockerfile`, `requirements.txt`).
3. In Space **Settings → Variables and secrets**, add:
   - `HF_MODEL_ID` = `YOUR_USERNAME/cyberbullying-bert-base`
4. Wait ~2 minutes for the Space to build, then copy its direct URL: `https://YOUR_USERNAME-cyberbullying-bert.hf.space`.

*(Shortcut: You can skip Step 2 and use Hugging Face Inference API directly by only setting `HF_MODEL_ID` and `HF_TOKEN` on Vercel, though a dedicated Space runs the exact Python `emoji.demojize` step as well.)*

### Step 3 — Deploy the Website on Vercel
1. Push this folder to GitHub (or deploy via Vercel CLI / Antigravity Vercel plugin).
2. Import the repository on [vercel.com/new](https://vercel.com/new).
3. In Vercel **Project Settings → Environment Variables**, add:
   - `HF_SPACE_API_URL` = `https://YOUR_USERNAME-cyberbullying-bert.hf.space`
   *(or `HF_MODEL_ID` + `HF_TOKEN` if using Inference API directly)*
4. Deploy and open your live `*.vercel.app` site!
