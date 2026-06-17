# SMS Spam Detection Web Application

## Project Overview
This is a Machine Learning based web application that detects whether an SMS message is Spam or Ham (Normal Message).

The application uses Natural Language Processing (NLP) and Machine Learning techniques to classify messages entered by the user.

---

## Features

- Detects Spam Messages
- Detects Ham (Normal) Messages
- Web Interface using Flask
- Machine Learning Model using Naive Bayes
- CountVectorizer for text processing

---

## Technologies Used

- Python
- Flask
- Pandas
- NLTK
- Scikit-learn
- HTML
- CountVectorizer
- Multinomial Naive Bayes

---

## Project Structure

spam-detection-project

├── app.py

├── train_model.py

├── spam_model.pkl

├── vectorizer.pkl

├── SMSSpamCollection

└── templates

    └── index.html

---

## How To Run

1. Install required libraries

pip install flask pandas nltk scikit-learn

2. Train the model

python train_model.py

3. Run the web application

python app.py

4. Open browser

http://127.0.0.1:5000

---

## Example Predictions

Input:
Congratulations! You won a free prize.

Output:
SPAM

Input:
Hey bro, let's meet tomorrow.

Output:
HAM

---

## Author

Umar Shaikh