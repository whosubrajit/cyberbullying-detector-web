"""
Run this cell at the bottom of your Kaggle notebook AFTER Cell 132
(when /kaggle/working/best_model has been saved) to upload your trained
BERT-base model to Hugging Face Hub with proper 6-class label names.
"""

# !pip install -q huggingface_hub
from huggingface_hub import login
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import joblib

# 1. Paste a Hugging Face Write token from https://huggingface.co/settings/tokens
HF_TOKEN = "hf_YOUR_WRITE_TOKEN"
REPO_ID = "YOUR_HF_USERNAME/cyberbullying-bert-base"
SAVE_DIR = "/kaggle/working/best_model"

login(token=HF_TOKEN)

# 2. Load saved model + label encoder and attach real class names to config.json
le = joblib.load(f"{SAVE_DIR}/label_encoder.joblib")
id2label = {i: cls for i, cls in enumerate(le.classes_)}
label2id = {cls: i for i, cls in enumerate(le.classes_)}

model = AutoModelForSequenceClassification.from_pretrained(SAVE_DIR)
model.config.id2label = id2label
model.config.label2id = label2id

tokenizer = AutoTokenizer.from_pretrained(SAVE_DIR)

# 3. Push both model weights and tokenizer to Hugging Face Hub
model.push_to_hub(REPO_ID)
tokenizer.push_to_hub(REPO_ID)

print(f"Uploaded BERT-base successfully to: https://huggingface.co/{REPO_ID}")
