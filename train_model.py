import os
import string
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score

# 1. Load Data
print("Loading data...")
df = pd.read_csv('train.txt', sep=';', header=None, names=['text', 'emotion'])

# 2. Text Preprocessing functions
def remove_punctuation(text):
    return text.translate(str.maketrans('', '', string.punctuation))

def remove_numbers(txt):
    return "".join([i for i in txt if not i.isdigit()])

def remove_emojis(txt):
    return "".join([i for i in txt if i.isascii()])

print("Preprocessing text...")
df['text'] = df['text'].astype(str).str.lower()
df['text'] = df['text'].apply(remove_punctuation)
df['text'] = df['text'].apply(remove_numbers)
df['text'] = df['text'].apply(remove_emojis)

# 3. Target Encoding
print("Encoding targets...")
label_encoder = LabelEncoder()
df['emotion_encoded'] = label_encoder.fit_transform(df['emotion'])

X = df['text']
y = df['emotion_encoded']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

# 4. Feature Extraction (TF-IDF handles tokenization and stopwords here)
print("Extracting features with TF-IDF...")
# Using built-in english stopwords is cleaner and faster than a custom loop
vectorizer = TfidfVectorizer(stop_words='english')
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# 5. Train Model
print("Training SGD Classifier Model...")
# loss='log_loss' enables predict_proba if we ever need it, but we can default to 'hinge' or 'log_loss'
model = SGDClassifier()
model.fit(X_train_tfidf, y_train)

# 6. Evaluate
y_pred = model.predict(X_test_tfidf)
acc = accuracy_score(y_test, y_pred)
print(f"Model Accuracy on Test Set: {acc:.4f}")

# 7. Save Artifacts
print("Saving artifacts to models/ directory...")
os.makedirs('models', exist_ok=True)
joblib.dump(model, 'models/sgd_model.joblib')
joblib.dump(vectorizer, 'models/tfidf_vectorizer.joblib')
joblib.dump(label_encoder, 'models/label_encoder.joblib')
print("Model training and export complete!")
