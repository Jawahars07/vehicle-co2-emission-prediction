"""
Flask web app for vehicle CO2-emission prediction.

Loads the Canada Fuel Consumption dataset, trains an XGBoost regressor at
startup, and serves a form where a user enters a vehicle's specs to get a
predicted CO2 figure (g/km) plus a plain-language status.

Config (DB creds, debug) comes from environment variables — see .env.example.
"""
import os

import joblib  # noqa: F401  (kept for optional model persistence)
import numpy as np
import pandas as pd
import mysql.connector
from flask import Flask, render_template, request
from werkzeug.security import generate_password_hash, check_password_hash

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import AdaBoostRegressor, GradientBoostingRegressor
from sklearn.naive_bayes import GaussianNB
import xgboost as xgb
from xgboost import XGBRegressor

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(BASE)
DATA = os.path.join(ROOT, "data", "Fuel_Consumption_2000-2022.csv")

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "dev-change-me")

# --- Database (configure via environment — see .env.example) ---
mydb = mysql.connector.connect(
    host=os.environ.get("DB_HOST", "localhost"),
    user=os.environ.get("DB_USER", "root"),
    password=os.environ.get("DB_PASSWORD", ""),
    port=os.environ.get("DB_PORT", "3306"),
    database=os.environ.get("DB_NAME", "fuel"),
)
mycursor = mydb.cursor()


def executionquery(query, values):
    mycursor.execute(query, values)
    mydb.commit()


def retrivequery1(query, values):
    mycursor.execute(query, values)
    return mycursor.fetchall()


def retrivequery2(query):
    mycursor.execute(query)
    return mycursor.fetchall()


# --- Train the model once at startup ---
df = pd.read_csv(DATA)
df.columns = df.columns.str.lower().str.strip()

categorical_columns = ["make", "model", "vehicle class", "transmission", "fuel"]
label_encoders = {}
for col in categorical_columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    label_encoders[col] = le

features = df.drop("emissions", axis=1)
target = df["emissions"]

scaler = StandardScaler()
features_scaled = scaler.fit_transform(features)

x_train, x_test, y_train, y_test = train_test_split(
    features_scaled, target, test_size=0.2, random_state=42)

model = XGBRegressor(objective="reg:squarederror", n_estimators=1000, learning_rate=0.05)
model.fit(x_train, y_train)


def encode_with_default(label_enc, value):
    """Encode a category, mapping unseen values to a dynamic 'unknown' class."""
    if value not in label_enc.classes_:
        if "unknown" not in label_enc.classes_:
            label_enc.classes_ = np.append(label_enc.classes_, "unknown")
        return label_enc.transform(["unknown"])[0]
    return label_enc.transform([value])[0]


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/home")
def home():
    return render_template("home.html")


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        email = request.form["email"]
        password = request.form["password"]
        c_password = request.form["c_password"]
        if password != c_password:
            return render_template("register.html", message="Passwords do not match!")
        existing = [r[0] for r in retrivequery2("SELECT UPPER(email) FROM users")]
        if email.upper() in existing:
            return render_template("register.html", message="This email ID already exists!")
        # store a salted hash, never the raw password
        executionquery(
            "INSERT INTO users (email, password) VALUES (%s, %s)",
            (email, generate_password_hash(password)))
        return render_template("login.html", message="Successfully Registered!")
    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form["email"]
        password = request.form["password"]
        existing = [r[0] for r in retrivequery2("SELECT UPPER(email) FROM users")]
        if email.upper() not in existing:
            return render_template("login.html", message="This email ID does not exist!")
        row = retrivequery1("SELECT password FROM users WHERE email = %s", (email,))
        if row and check_password_hash(row[0][0], password):
            global user_email
            user_email = email
            return render_template("home.html")
        return render_template("login.html", message="Invalid Password!")
    return render_template("login.html")


@app.route("/algorithm", methods=["GET", "POST"])
def algorithm():
    if request.method == "POST":
        algorithm_type = request.form["algorithm"]
        y_pred = None
        if algorithm_type == "knn":
            y_pred = KNeighborsRegressor(n_neighbors=5).fit(x_train, y_train).predict(x_test)
        elif algorithm_type == "decision_tree":
            y_pred = DecisionTreeRegressor(random_state=42).fit(x_train, y_train).predict(x_test)
        elif algorithm_type == "adaboost":
            y_pred = AdaBoostRegressor(n_estimators=100, random_state=42).fit(x_train, y_train).predict(x_test)
        elif algorithm_type == "xgboost":
            y_pred = xgb.XGBRegressor(objective="reg:squarederror", n_estimators=100,
                                      learning_rate=0.05, random_state=42).fit(x_train, y_train).predict(x_test)
        elif algorithm_type == "gradient_boosting":
            y_pred = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1,
                                               random_state=42).fit(x_train, y_train).predict(x_test)
        elif algorithm_type == "naive_bayes":
            bins = 10
            y_train_b = pd.cut(y_train, bins=bins, labels=False)
            gnb = GaussianNB().fit(x_train, y_train_b)
            edges = np.linspace(min(y_train), max(y_train), bins + 1)
            centers = (edges[:-1] + edges[1:]) / 2
            y_pred = centers[gnb.predict(x_test)]
        else:
            return render_template("algorithm.html", error="Unsupported algorithm type.")

        accuracy = {
            "Mean Squared Error": round(mean_squared_error(y_test, y_pred), 2),
            "Mean Absolute Error": round(mean_absolute_error(y_test, y_pred), 2),
        }
        return render_template("algorithm.html", algorithm=algorithm_type, accuracy=accuracy)
    return render_template("algorithm.html")


@app.route("/prediction", methods=["GET", "POST"])
def prediction():
    try:
        year = int(request.form["year"])
        make = request.form["make"].strip().lower()
        model_input = request.form["model"].strip().lower()
        vehicle_class = request.form["vehicle_class"].strip().lower()
        engine_size = float(request.form["engine_size"])
        cylinders = int(request.form["cylinders"])
        transmission = request.form["transmission"].strip().lower()
        fuel = request.form["fuel"].strip().lower()
        fuel_consumption = float(request.form["fuel_consumption"])
        hwy = float(request.form["hwy"])
        comb = float(request.form["comb"])
        mpg = float(request.form["mpg"])

        prepared = np.array([[year,
                              encode_with_default(label_encoders["make"], make),
                              encode_with_default(label_encoders["model"], model_input),
                              encode_with_default(label_encoders["vehicle class"], vehicle_class),
                              engine_size, cylinders,
                              encode_with_default(label_encoders["transmission"], transmission),
                              encode_with_default(label_encoders["fuel"], fuel),
                              fuel_consumption, hwy, comb, mpg]])
        predicted = abs(model.predict(scaler.transform(prepared))[0])
        formatted = f"{predicted:.2f} g/km"

        if predicted <= 200:
            status = f"Excellent — low emissions. Keep it up for a greener footprint. Emissions: {formatted}"
        elif predicted <= 400:
            status = f"Moderate emissions. Consider steps to improve fuel efficiency. Emissions: {formatted}"
        else:
            status = f"High emissions. A vehicle check is recommended for optimal performance. Emissions: {formatted}"

        return render_template("prediction.html", vehicle_status=status, prediction=formatted)
    except Exception as e:
        print(f"Error during prediction: {e}")
        return render_template("prediction.html", error_message="An error occurred during prediction!")


@app.route("/graph")
def graph():
    return render_template("graph.html")


if __name__ == "__main__":
    app.run(debug=os.environ.get("FLASK_DEBUG", "0") == "1")
