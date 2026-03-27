import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from preprocess import clean_text

df = pd.read_csv("data/news1.csv")
df['text'] = df['text'].apply(clean_text)

tfidf = TfidfVectorizer()
X = tfidf.fit_transform(df['text'])

y = df['category']

model = MultinomialNB()
model.fit(X, y)

pickle.dump(model, open("model/model.pkl", "wb"))
pickle.dump(tfidf, open("model/vectorizer.pkl", "wb"))

print("Model trained successfully!")