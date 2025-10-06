from tensorflow.keras.preprocessing.sequence import pad_sequences

def predict_text(model, tokenizer, label_encoder, text, max_len=100):
    sequence = tokenizer.texts_to_sequences([text])
    padded = pad_sequences(sequence, maxlen=max_len)
    prediction = model.predict(padded)
    label = (prediction > 0.5).astype(int)
    return label_encoder.inverse_transform(label)[0]
