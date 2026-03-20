import os
import fitz 
import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

def extract_text_from_pdf(pdf_path):
    try:
        text = ""
        with fitz.open(pdf_path) as doc:
            for page in doc:
                text += page.get_text()
        return text if len(text.strip()) > 100 else None
    except Exception:
        return None

# Configuration
DATA_DIR = r"data\data"
MODEL_NAME = 'resume_analyzer.pkl'

documents = []
labels = []

if not os.path.exists(DATA_DIR):
    print(f"Error: Directory {DATA_DIR} not found.")
    exit()

print("--- Starting FULL PDF extraction ---")
categories = [d for d in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, d))]

for category in categories:
    cat_path = os.path.join(DATA_DIR, category)
    pdf_files = [f for f in os.listdir(cat_path) if f.endswith('.pdf')]
    print(f"Processing {category}: {len(pdf_files)} files...")
    
    for pdf_file in pdf_files:
        full_path = os.path.join(cat_path, pdf_file)
        text = extract_text_from_pdf(full_path)
        if text:
            documents.append(text)
            labels.append(category)

# Create Training Pipeline
# Using 30k features and trigrams to capture complex industry terms
print(f"\nExtraction complete. Total resumes: {len(documents)}")
print("Training the Global Classifier...")

pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(stop_words='english', max_features=30000, ngram_range=(1, 3))),
    ('clf', LogisticRegression(class_weight='balanced', max_iter=2000))
])

pipeline.fit(documents, labels)

# Save the Model
with open(MODEL_NAME, 'wb') as f:
    pickle.dump(pipeline, f)

print(f"SUCCESS: Model saved as {MODEL_NAME}")