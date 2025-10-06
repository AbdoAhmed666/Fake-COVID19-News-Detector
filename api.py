import pandas as pd
from src.text_cleaner import clean_text

# قراءة البيانات
df = pd.read_csv('final_news_dataset.csv')
df['combined'] = df[['title', 'text']].fillna('').agg(' '.join, axis=1)
df['clean_combined'] = df['combined'].apply(clean_text)
df = df[df['clean_combined'].str.strip() != '']
df.to_csv('preprocessed_news_dataset.csv', index=False)
print(f"\u2705 Preprocessed Data Saved. Shape: {df.shape}")

