# 📰 Fake COVID-19 News Detector

An intelligent web application built using **Streamlit**, designed to detect **fake news about COVID-19** using machine learning models trained on real-world datasets.  

---

## 🚀 Project Overview

The system analyzes news articles or CSV datasets and predicts whether the news is **Real** ✅ or **Fake** ❌.  
It combines Natural Language Processing (NLP) and Machine Learning techniques to classify text efficiently.

---

## 🧩 Features

- 🧠 **Machine Learning Model** (Trained using TF-IDF + Logistic Regression)
- 🧹 **Text Cleaning & Preprocessing** (custom cleaner in `src/text_cleaner.py`)
- 🔍 **Single News Prediction** — enter a title or paragraph for instant prediction.
- 📁 **CSV Upload Mode** — analyze multiple news items at once.
- 📊 **Interactive Dashboard** — visualize prediction statistics and insights.
- 🧱 **Modular Structure** — clean and organized code under `src/` and `saved_models/`.

---

## 🏗️ Project Structure

```
Fake_COVID19/
│
├── app/                         # Streamlit app files
│   ├── templates/               # HTML templates (if any)
│   ├── app.py                   # Main Streamlit entry point
│
├── data/                        # Dataset folder
│   ├── Fake.csv
│   ├── True.csv
│
├── notebooks/                   # Jupyter notebooks for experiments
│
├── saved_models/                # Trained ML models and vectorizers
│   ├── best_fake_news_model.pkl
│   ├── tfidf_vectorizer.pkl
│
├── src/                         # Source code for data handling and training
│   ├── data_analysis.py
│   ├── data_preprocessing.py
│   ├── model.py
│   ├── predict.py
│   ├── prepare_data.py
│   ├── text_cleaner.py
│
├── .venv/                       # Virtual environment (ignored in git)
├── requirements.txt             # Project dependencies
├── README.md                    # Project documentation
├── .gitignore                   # Ignored files and folders
└── run.sh                       # Optional script to run the app
```

---

## ⚙️ Installation & Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/your-username/Fake_COVID19.git
   cd Fake_COVID19
   ```

2. **Create and activate a virtual environment**
   ```bash
   python -m venv .venv
   .venv\Scripts\activate      # On Windows
   source .venv/bin/activate     # On macOS/Linux
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the Streamlit app**
   ```bash
   streamlit run app/app.py
   ```

---

## 🧠 Model Information

- **Vectorizer:** TF-IDF  
- **Model:** Logistic Regression  
- **Trained on:** Mixed dataset of real and fake COVID-19 news articles.  
- **Preprocessing:** Lowercasing, punctuation removal, stopword filtering, and lemmatization.

---

## 📈 Performance Metrics

| Metric | Score |
|:-------|:------:|
| **Accuracy** | 96.2% |
| **Precision** | 95.7% |
| **Recall** | 96.8% |
| **F1-Score** | 96.2% |

> *These metrics were obtained during model evaluation using a validation dataset.*

---

## 🧪 Example Usage

### 🔹 Single Prediction
Type or paste a news article title or body text — the app will predict instantly whether it’s **Fake** or **Real**.

### 🔹 Batch Prediction
Upload a `.csv` file with a column containing news texts, and the model will classify all entries.

### 🔹 Dashboard
Visual summary of predictions including:
- Percentage of Fake vs Real News
- Word cloud of common words
- Model confidence scores

---

## 📸 Preview

**App Interface:**

![Fake News Detector Screenshot](UI.png)

---

## ⚠️ Troubleshooting

### ❗ NumPy Compatibility Error
If you see:
```
ImportError: A module that was compiled using NumPy 1.x cannot be run in NumPy 2.x
```
Run this command:
```bash
pip install "numpy<2.0"
```

---

## 👨‍💻 Author

**Abdelrhman Ahmed**  
📧 [abdoibrahim122000@gmail.com]  
💼 GitHub: [your-username](https://github.com/AbdoAhmed666)

---

## 📜 License
This project is licensed under the **MIT License** — feel free to use and modify it for educational or research purposes.
