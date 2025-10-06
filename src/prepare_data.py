import pandas as pd
import os

fake_path = r'D:\projects\Fake_COVID19\data\Fake.csv'
true_path = r'D:\projects\Fake_COVID19\data\True.csv'


fake_df = pd.read_csv(fake_path)
true_df = pd.read_csv(true_path)

fake_df['label'] = 0  # Fake News
true_df['label'] = 1  # Real News

df = pd.concat([fake_df, true_df], ignore_index=True)
df = df[['title', 'text', 'label']]
df.to_csv('final_news_dataset.csv', index=False)

print(f"✅ Final Dataset Saved. Shape: {df.shape}")
