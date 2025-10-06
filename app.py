import streamlit as st
import joblib
import pandas as pd
import datetime
import os
from src.text_cleaner import clean_text

# Load model and vectorizer
model = joblib.load('saved_models/best_fake_news_model.pkl')
vectorizer = joblib.load('saved_models/tfidf_vectorizer.pkl')

# Page configuration
st.set_page_config(
    page_title="Fake News Detector",
    page_icon="📰",
    layout="wide"
)

# Main title
st.markdown("<h1 style='text-align: center;'>📰 Fake News Detector</h1>", unsafe_allow_html=True)
st.markdown("---")

# Sidebar navigation
page = st.sidebar.radio("📋 Navigation", ["🔍 Single Prediction", "📁 Upload CSV", "📊 Dashboard"])

# 1. Single Prediction
if page == "🔍 Single Prediction":
    st.subheader("🔍 Analyze a Single News Article")
    st.markdown("Enter a **news title or content**, and the system will predict if it's **Real ✅** or **Fake ❌**.")

    user_input = st.text_area("📝 Enter News Text:", height=200, placeholder="Type or paste news content here...")

    if st.button("🔎 Predict"):
        if not user_input.strip():
            st.warning("⚠️ Please enter some text.")
        else:
            clean_input = clean_text(user_input)
            features = vectorizer.transform([clean_input])
            prediction = model.predict(features)[0]
            result = 'Fake ❌' if prediction == 0 else 'Real ✅'

            st.success(f"🧠 Prediction Result: **{result}**")

            # Save to history
            timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            history_entry = pd.DataFrame([[timestamp, user_input, result]], columns=['timestamp', 'text', 'prediction'])
            if os.path.exists('history.csv'):
                history_entry.to_csv('history.csv', mode='a', header=False, index=False)
            else:
                history_entry.to_csv('history.csv', index=False)

# 2. Upload CSV
elif page == "📁 Upload CSV":
    st.subheader("📁 Batch Prediction from CSV")
    st.markdown("Upload a **CSV file** with `title` and `text` columns. The system will analyze each row.")

    uploaded_file = st.file_uploader("📤 Upload CSV File", type="csv")

    if uploaded_file:
        try:
            df = pd.read_csv(uploaded_file)

            if 'title' not in df.columns or 'text' not in df.columns:
                st.error("🚫 CSV must contain both 'title' and 'text' columns.")
            else:
                df['combined'] = df[['title', 'text']].fillna('').agg(' '.join, axis=1)
                df['clean_combined'] = df['combined'].apply(clean_text)
                features = vectorizer.transform(df['clean_combined'])
                predictions = model.predict(features)
                df['prediction'] = ['Fake ❌' if p == 0 else 'Real ✅' for p in predictions]

                st.success("✅ Predictions Completed!")
                st.dataframe(df[['title', 'text', 'prediction']], use_container_width=True)

                # Save predictions
                output_path = 'csv_predictions.csv'
                df.to_csv(output_path, index=False)
                st.download_button("💾 Download Results CSV", data=open(output_path, 'rb'), file_name="predictions.csv")

        except Exception as e:
            st.error(f"❌ Error processing file: {e}")

# 3. Dashboard
elif page == "📊 Dashboard":
    st.subheader("📊 Prediction Dashboard")
    st.markdown("See stats and history of your predictions.")

    if os.path.exists('history.csv'):
        history = pd.read_csv('history.csv')

        st.markdown("### 🕒 Last 10 Predictions")
        st.dataframe(history.tail(10), use_container_width=True)

        st.markdown("### 📈 Prediction Statistics")
        counts = history['prediction'].value_counts()
        st.bar_chart(counts)

        with st.expander("🗑️ Clear History"):
            if st.button("Delete History"):
                os.remove("history.csv")
                st.success("✅ History cleared.")
    else:
        st.info("ℹ️ No prediction history found. Try making a prediction first.")

