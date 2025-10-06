import pandas as pd
import matplotlib.pyplot as plt

# ✅ Load cleaned data
df = pd.read_csv('preprocessed_covid_news_dataset.csv')  # أو غيري المسار حسب مكان الملف

# ✅ Show class balance
label_counts = df['label'].value_counts()
print(f"📊 Class Distribution:\n{label_counts}")

# ✅ Visualize the balance
plt.figure(figsize=(6, 4))
label_counts.plot(kind='bar', color=['red', 'green'])
plt.xticks([0, 1], ['Fake', 'Real'], rotation=0)
plt.title('Class Distribution')
plt.ylabel('Number of Samples')
plt.show()
