import pickle
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
# Load dataset
df = pd.read_csv("SMSSpamCollection", sep='\t', names=["label", "message"])

# Show first 5 rows
print(df.head())
import pandas as pd

# Load dataset
df = pd.read_csv("SMSSpamCollection", sep='\t', names=["label", "message"])

# Show first 5 rows
print(df.head())

# Dataset shape
print("\nDataset Shape:")
print(df.shape)

# Label counts
print("\nSpam vs Ham Count:")
print(df["label"].value_counts())
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# Download NLTK data
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')

# Example message
sample_message = "Congratulations! You won a free ticket"

# Convert to lowercase
sample_message = sample_message.lower()

# Tokenize words
words = word_tokenize(sample_message)

# Remove stopwords
filtered_words = [word for word in words if word not in stopwords.words('english')]

print("\nProcessed Words:")
print(filtered_words)

# Initialize CountVectorizer
cv = CountVectorizer()

# Convert messages into numbers
X = cv.fit_transform(df["message"])

print("\nShape of transformed data:")
print(X.shape)

from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# Features aur labels
y = df['label']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model banana
model = MultinomialNB()

# Model train karna
model.fit(X_train, y_train)

# Save model
with open("spam_model.pkl", "wb") as file:
    pickle.dump(model, file)

with open("vectorizer.pkl", "wb") as file:
    pickle.dump(cv, file)

print("Vectorizer saved successfully!")

print("Model saved successfully!")

# Prediction
y_pred = model.predict(X_test)

# Accuracy print
print("\nModel Accuracy:")
print(accuracy_score(y_test, y_pred))

