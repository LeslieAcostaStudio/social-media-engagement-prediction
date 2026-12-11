# ================================
# 📦 1. Import libraries
# ================================
import pandas as pd
import re

import plt
from matplotlib import pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

# ================================
# 📂 2. Load dataset
# ================================
file_path = "tumblr_cleaned_dataset.csv"

df = pd.read_csv(file_path)

print("✅ Dataset Loaded")
print("\nColumns:\n", df.columns)
print("\nPreview:\n", df.head())

# ================================
# 🧪 3. Basic checks
# ================================
print("\nMissing values:\n", df.isna().sum())
print("\nLabel distribution:\n", df["high_engagement"].value_counts())

# ================================
# 🧹 4. Final text cleanup (safety step)
# ================================
def clean_text(text):
    if pd.isna(text):
        return ""
    text = text.lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

df["clean_text"] = df["clean_text"].apply(clean_text)

# Remove empty rows
df = df[df["clean_text"] != ""]

print("\n✅ Text validated")

# ================================
# 🔢 5. TF-IDF Feature Creation
# ================================
vectorizer = TfidfVectorizer(max_features=5000)

X = vectorizer.fit_transform(df["clean_text"])
y = df["high_engagement"]

print("\n✅ TF-IDF Created")
print("Feature matrix shape:", X.shape)

# ================================
# ✂️ 6. Train-Test Split
# ================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\n✅ Train-Test Split Done")
print("Train shape:", X_train.shape)
print("Test shape:", X_test.shape)

# ================================
# 📊 7. Quick sanity check
# ================================
print("\nSample labels:", y_train[:5])

# ================================
# 💾 8. Save outputs (for modeling)
# ================================
import pickle
import numpy as np
import scipy.sparse

# Save TF-IDF vectorizer
with open("tfidf_vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

# Save feature matrices
scipy.sparse.save_npz("X_train.npz", X_train)
scipy.sparse.save_npz("X_test.npz", X_test)

# Save labels
np.save("y_train.npy", y_train)
np.save("y_test.npy", y_test)

print("\n🎉 Everything saved successfully!")
# ================================
# 📦 1. Import libraries
# ================================
import numpy as np
import scipy.sparse
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# ================================
# 📂 2. Load saved data
# ================================
X_train = scipy.sparse.load_npz("X_train.npz")
X_test = scipy.sparse.load_npz("X_test.npz")

y_train = np.load("y_train.npy")
y_test = np.load("y_test.npy")

# ================================
# 🤖 3. Train Naive Bayes model
# ================================
nb_model = MultinomialNB()
nb_model.fit(X_train, y_train)

print("✅ Naive Bayes Model Trained")

# ================================
# 📊 4. Predictions
# ================================
y_pred_nb = nb_model.predict(X_test)

# ================================
# 📈 5. Evaluation
# ================================
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

accuracy = accuracy_score(y_test, y_pred_nb)

print("\n🎯 Accuracy:", accuracy)

print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred_nb))

print("\nClassification Report:\n", classification_report(y_test, y_pred_nb))

from sklearn.naive_bayes import MultinomialNB

nb_model = MultinomialNB()
nb_model.fit(X_train, y_train)

y_pred_nb = nb_model.predict(X_test)

print("Naive Bayes Accuracy:", accuracy_score(y_test, y_pred_nb))

from sklearn.linear_model import LogisticRegression

model = LogisticRegression(max_iter=1000, class_weight="balanced")
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Report:\n", classification_report(y_test, y_pred))

#Validation/Insights
from sklearn.naive_bayes import MultinomialNB

nb = MultinomialNB()
nb.fit(X_train, y_train)

y_pred_nb = nb.predict(X_test)

print("NB Accuracy:", accuracy_score(y_test, y_pred_nb))
print(confusion_matrix(y_test, y_pred_nb))
print(classification_report(y_test, y_pred_nb))

from sklearn.metrics import roc_auc_score

# Get probabilities for class 1 (high engagement)
y_probs = model.predict_proba(X_test)[:, 1]

# Compute ROC-AUC
roc_auc = roc_auc_score(y_test, y_probs)

print("ROC-AUC Score:", roc_auc)

from sklearn.model_selection import cross_val_score

cv_scores = cross_val_score(model, X, y, cv=5, scoring='accuracy')

print("Cross-validation scores:", cv_scores)
print("Average CV accuracy:", cv_scores.mean())

import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

# Plot confusion matrix (Logistic Regression)
disp = ConfusionMatrixDisplay.from_predictions(y_test, y_pred)

# Make it red
disp.im_.set_cmap('Reds')

# Make background transparent
plt.gcf().patch.set_alpha(0)

plt.title("Logistic Regression Confusion Matrix")

plt.savefig("confusion_matrix.png", transparent=True)