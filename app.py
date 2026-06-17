from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

# Load model
with open("spam_model.pkl", "rb") as file:
    model = pickle.load(file)

# Load vectorizer
with open("vectorizer.pkl", "rb") as file:
    vectorizer = pickle.load(file)


@app.route("/", methods=["GET", "POST"])
def home():

    prediction = ""

    if request.method == "POST":
        message = request.form["message"]

        message_vector = vectorizer.transform([message])

        result = model.predict(message_vector)

        if result[0] == "spam":
            prediction = "🚨 SPAM MESSAGE DETECTED!"
        else:
            prediction = "✅ HAM (NORMAL MESSAGE)"

    return render_template("index.html", prediction=prediction)


if __name__ == "__main__":
    app.run(debug=True)