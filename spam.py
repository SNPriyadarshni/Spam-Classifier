import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix
import joblib
import numpy as np

# ----------------------------
# Load dataset
# ----------------------------
df = pd.read_csv("./spam.csv", encoding='latin-1')[['v1','v2']]
df.columns = ['label','text']
df = df.dropna().reset_index(drop=True)

# ----------------------------
# Train/Test Split
# ----------------------------
X = df['text']
y = df['label']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# ----------------------------
# Pipeline: TF-IDF + Naive Bayes
# ----------------------------
pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(stop_words='english', ngram_range=(1,2))),
    ('clf', MultinomialNB())
])

# Train
pipeline.fit(X_train, y_train)

# ----------------------------
# Evaluate
# ----------------------------
y_pred = pipeline.predict(X_test)
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

# ----------------------------
# Save model
# ----------------------------
joblib.dump(pipeline, "./nb_model.pkl")
print("\nModel saved as ./nb_model.pkl")

# ----------------------------
# Visualize top spam-indicating words
# ----------------------------
vectorizer = pipeline.named_steps['tfidf']
clf = pipeline.named_steps['clf']

feature_names = vectorizer.get_feature_names_out()
# 1 = spam class
top_spam_idx = np.argsort(clf.feature_log_prob_[1])[::-1][:20]  
top_spam_words = [feature_names[i] for i in top_spam_idx]

print("\nTop spam-indicating words:")
print(top_spam_words)
