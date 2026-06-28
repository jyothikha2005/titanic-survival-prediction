from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

model = joblib.load("titanic_model.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    pclass = int(request.form["pclass"])
    sex = int(request.form["sex"])
    age = float(request.form["age"])
    sibsp = int(request.form["sibsp"])
    parch = int(request.form["parch"])
    fare = float(request.form["fare"])
    embarked = int(request.form["embarked"])

    data = np.array([[pclass, sex, age, sibsp, parch, fare, embarked]])

    prediction = model.predict(data)

    if prediction[0] == 1:
        result = "Passenger Survived"
    else:
        result = "Passenger Did Not Survive"

    return render_template("index.html", prediction=result)

if __name__ == "__main__":
    app.run(debug=True)