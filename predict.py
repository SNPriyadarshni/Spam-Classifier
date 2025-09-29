import joblib
import numpy as np

# Load trained pipeline
model = joblib.load("./nb_model.pkl")

# Extract TF-IDF vectorizer and classifier for explanation
vectorizer = model.named_steps['tfidf']
clf = model.named_steps['clf']

feature_names = vectorizer.get_feature_names_out()
spam_word_indices = np.argsort(clf.feature_log_prob_[1])[::-1][:20]  # top 20 spam words
top_spam_words = set(feature_names[i] for i in spam_word_indices)

# Test messages
examples = [
    "Congratulations! You won a $1000 gift card. Click here!",
    "Hey, are we meeting for lunch tomorrow?",
    "Don't forget to submit the report by tomorrow."
]

for msg in examples:
    pred = model.predict([msg])[0]

    # Find top spam words present in the message
    msg_tokens = msg.lower().split()
    matched_words = [w for w in msg_tokens if w in top_spam_words]

    print(f"Message: {msg}")
    print(f"Prediction: {pred}")
    if matched_words:
        print(f"Spam-indicating words found: {matched_words}")
    else:
        print("No top spam words found.")
    print("\n")
