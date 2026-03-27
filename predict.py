import pickle
from preprocess import clean_text

model = pickle.load(open("model/model.pkl", "rb"))
tfidf = pickle.load(open("model/vectorizer.pkl", "rb"))

def predict_news(text):
    text = clean_text(text)
    vector = tfidf.transform([text])
    return str(model.predict(vector)[0])