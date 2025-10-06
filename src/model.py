import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
from imblearn.over_sampling import SMOTE
import joblib
import os

# تحميل البيانات
df = pd.read_csv('preprocessed_news_dataset.csv')
X_raw = df['clean_combined'].fillna('')
y = df['label']

# تحويل النصوص إلى مميزات
vectorizer = TfidfVectorizer(max_features=10000)
X = vectorizer.fit_transform(X_raw)

# موازنة البيانات
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X, y)

# تقسيم البيانات
X_train, X_test, y_train, y_test = train_test_split(
    X_resampled, y_resampled, test_size=0.2, random_state=42, stratify=y_resampled)

# النماذج المختلفة
models = {
    'Random Forest': RandomForestClassifier(random_state=42),
    'SVM': SVC(probability=True, random_state=42),
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42)
}

# التدريب والتقييم
results = {}
for name, model_instance in models.items():
    model_instance.fit(X_train, y_train)
    y_pred = model_instance.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    results[name] = acc
    print(f"\n🧩 Model: {name}")
    print(f"📊 Accuracy: {acc * 100:.2f}%")
    print(classification_report(y_test, y_pred))



# اختيار أفضل نموذج
best_model_name = max(results, key=results.get)
best_model = models[best_model_name]
print(f"\n🏆 Best Model: {best_model_name} with Accuracy: {results[best_model_name] * 100:.2f}%")


# حفظ النموذج وأداة التحويل
os.makedirs('saved_models', exist_ok=True)
joblib.dump(best_model, 'saved_models/best_fake_news_model.pkl')
joblib.dump(vectorizer, 'saved_models/tfidf_vectorizer.pkl')
print("✅ النموذج وأداة التحويل تم حفظهم بنجاح")
