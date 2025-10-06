
import pandas as pd
import re
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import nltk

nltk.download('stopwords')
stop_words = set(stopwords.words('english'))
stemmer = PorterStemmer()

def clean_text(text):
    if pd.isna(text): return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|https\S+", '', text)
    text = re.sub(r'[^a-z\s]', '', text)
    return ' '.join([stemmer.stem(word) for word in text.split() if word not in stop_words])

# ✅ قراءة البيانات وتجهيز النص
df = pd.read_csv('final_news_dataset.csv')
df['combined'] = df[['title', 'text']].fillna('').agg(' '.join, axis=1)
df['clean_combined'] = df['combined'].apply(clean_text)
df = df[df['clean_combined'].str.strip() != '']
df.to_csv('preprocessed_news_dataset.csv', index=False)
print(f"✅ Preprocessed Data Saved. Shape: {df.shape}")
