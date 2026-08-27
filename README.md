# 🔍 AI-Powered Plagiarism Detection Platform
# منصة كشف الانتحال بالذكاء الاصطناعي

<div align="center">

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.138-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-19-61DAFB?style=for-the-badge&logo=react&logoColor=black)
![XGBoost](https://img.shields.io/badge/XGBoost-Classifier-FF6600?style=for-the-badge)
![Sentence Transformers](https://img.shields.io/badge/MiniLM-Fine--Tuned-FF4B4B?style=for-the-badge)

**A web platform that detects plagiarism between documents using a hybrid AI model combining XGBoost and a fine-tuned Sentence Transformer.**

منصة ويب لكشف الانتحال بين النصوص باستخدام نموذج هجين يجمع بين XGBoost ونموذج Sentence Transformer مضبوط على بيانات PAN.

</div>

---

## 📋 Table of Contents | الفهرس

- [Overview](#-overview)
- [How It Works](#-how-it-works)
- [Detection Method](#-detection-method)
- [Tech Stack](#-tech-stack)
- [Installation](#-installation)
- [Usage](#-usage)
- [API Reference](#-api-reference)
- [Project Structure](#-project-structure)
- [Author](#-author)

---

## 🌐 Overview

The system compares a **suspicious text** against a **source text** at sentence level. For each suspicious sentence, it finds the most similar source sentence using two AI models, highlights detected passages, and calculates a coverage percentage.

يقارن النظام النص المشبوه بالنص المصدر على مستوى الجمل، ثم يحدد أفضل تطابق، ويظلل المقاطع المكتشفة، ويحسب نسبة التغطية.

---

## ⚙️ How It Works

```text
Input: Suspicious Text + Source Text
         ↓
   Split into sentences
         ↓
   Compare each suspicious sentence against all source sentences
         ↓
   Compute Fusion Score: 30% XGBoost + 70% Fine-Tuned MiniLM
         ↓
   Select best match per sentence
         ↓
   Merge consecutive flagged sentences into passages
         ↓
Output: Plagiarism % + Highlighted passages + JSON results
```

---

## 🧠 Detection Method

The system uses a **Fusion Model** combining two complementary approaches:

| Component | Weight | Purpose |
|-----------|--------|---------|
| XGBoost Classifier | 30% | Surface similarity using Jaccard, TF-IDF, N-Gram, word overlap, and length |
| Fine-Tuned MiniLM | 70% | Semantic similarity and paraphrase detection |

### Decision Thresholds

| Setting | Value |
|---------|------:|
| XGBoost threshold | 0.80 |
| MiniLM threshold | 0.47 |
| Final Fusion threshold | 0.495 |

### XGBoost Features

- `jaccard_similarity`
- `tfidf_cosine_similarity`
- `word_overlap_ratio`
- `char_ngram_similarity`
- `length_difference`

### Sentence Transformer

- Base model: `sentence-transformers/all-MiniLM-L6-v2`
- Fine-tuned on: **PAN plagiarism dataset**
- Loss: `CosineSimilarityLoss`
- Training: 3 epochs

---

## 🛠️ Tech Stack

### Backend

| Technology | Version | Purpose |
|-----------|---------|---------|
| Python | 3.11 | Core language |
| FastAPI | 0.138 | REST API framework |
| XGBoost | 3.2 | Traditional ML classifier |
| Sentence Transformers | 5.6 | Semantic embeddings |
| PyTorch | 2.11 | Deep learning runtime |
| Scikit-learn | 1.9 | TF-IDF and similarity calculations |
| Pandas / NumPy | 3.0.5 / 2.4.6 | Data processing |
| Uvicorn | 0.49 | ASGI server |

### Frontend

| Technology | Purpose |
|-----------|---------|
| React 19 | User interface |
| Vite | Build tool |
| Framer Motion | Animations |
| React Circular Progressbar | Plagiarism percentage display |

### AI Models

- `XGBoost` — trained on engineered plagiarism features.
- `all-MiniLM-L6-v2` — fine-tuned on PAN plagiarism pairs.

---

## ⚡ Installation

### Prerequisites

- Python 3.11+
- Node.js and npm
- Git

### Backend Setup

```bash
cd "كشف الغش/backend"
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux/macOS:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> **PyTorch note:** The requirements file reflects the CUDA build used in development. For CPU-only systems, install the appropriate CPU build of PyTorch first.

### Run Backend

```bash
uvicorn app:app --host 127.0.0.1 --port 8000 --reload
```

Health check:

```text
GET http://127.0.0.1:8000/health
```

Expected response:

```json
{
  "status": "ok",
  "model_loaded": true,
  "fine_tuned_model_loaded": true,
  "fusion_ready": true
}
```

### Frontend Setup

```bash
cd "Plagiarism Detection Dashboard"
npm install
npm run dev
```

Open the URL shown in the terminal, usually `http://localhost:5173`.

---

## 🖥️ Usage

1. Start the Backend and verify that `/health` reports `fusion_ready: true`.
2. Open the frontend in a browser.
3. Paste the reference document into **Source Text**.
4. Paste the document to check into **Suspicious Text**.
5. Click **Check for Plagiarism**.
6. Review the plagiarism percentage, suspicious passages, similarity scores, and highlighted text.
7. Click **New Analysis** to start another check.

---

## 🔌 API Reference

Base URL: `http://localhost:8000`

### Health Check

```http
GET /health
```

### Analyze Documents

```http
POST /analyze-document
Content-Type: application/json
```

Request:

```json
{
  "suspicious_text": "Machine learning is a branch of artificial intelligence.",
  "source_text": "Machine learning is a branch of artificial intelligence. Ocean currents affect the climate."
}
```

Example response:

```json
{
  "success": true,
  "total_matches": 1,
  "plagiarism_percentage": 61,
  "passages": [
    {
      "passage_id": 0,
      "start_char": 0,
      "end_char": 57,
      "score": 0.99
    }
  ],
  "matches": [
    {
      "suspicious_sentence_id": 0,
      "source_sentence_id": 0,
      "prediction": 1,
      "fusion_score": 0.99,
      "score_xgb": 0.999,
      "score_ft": 1.0,
      "start_char": 0,
      "end_char": 57
    }
  ]
}
```

`plagiarism_percentage` is calculated as the percentage of suspicious-text characters contained within flagged passages.

Full API documentation is available at `http://localhost:8000/docs`.

---

## 📁 Project Structure

```text
├── كشف الغش/
│   ├── backend/
│   │   ├── app.py                  # FastAPI application
│   │   ├── model_service.py        # Detection and Fusion logic
│   │   ├── best_model_100.pkl      # Trained XGBoost model
│   │   └── requirements.txt        # Python dependencies
│   ├── Task1/                      # Data preparation and features
│   ├── Task2/                      # XGBoost training and evaluation
│   ├── Task3/                      # Comparison experiments
│   ├── Task4/                      # Document-level comparison
│   ├── Task5/                      # Passage merging
│   └── Task6/                      # Final evaluation
├── Fine_Tuning/
│   ├── src/
│   │   ├── train.py                # MiniLM fine-tuning
│   │   ├── model_loader.py         # Model loading utility
│   │   └── data_loader.py          # Dataset loader
│   ├── models/pan_minilm_final/    # Fine-tuned MiniLM
│   └── data/                       # PAN datasets
└── Plagiarism Detection Dashboard/
    ├── src/
    │   ├── App.jsx                 # Main application state
    │   ├── components/             # UI components
    │   └── services/plagiarismService.js # API communication
    └── package.json
```

---

## 👨‍💻 Author

**Hadi MG** — AI & Backend Developer

- Fourth-year Computer Science student, AI specialization.
- Built the data pipeline, model training, fine-tuning, API, and frontend integration.
- Experienced in Laravel REST API development.

[![GitHub](https://img.shields.io/badge/GitHub-MG22Hadi-181717?style=flat&logo=github)](https://github.com/MG22Hadi)

---

## 📄 License

This project was developed as an academic research project and portfolio piece.
