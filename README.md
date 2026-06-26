# Vehicle CO₂ Emission Prediction

Predict a vehicle's **CO₂ emissions (g/km)** from its spec sheet — engine size,
cylinders, transmission, fuel type and fuel-consumption ratings — using machine
learning, and serve it through a Flask web app.

Four regression models are compared; **XGBoost wins by a wide margin** (MSE ≈ 1.53).
Built as a B.Tech final-year project on the public Canada *Fuel Consumption Ratings*
dataset (2000–2022, ~22.5k vehicles).

---

## Results

Models trained on the same train/test split, scored by Mean Squared Error (lower = better):

| Model    | MSE ↓     |
|----------|-----------|
| **XGBoost** | **1.53** |
| SVM      | 2.56      |
| LSTM     | 9.45      |
| KNN      | 15.97     |

XGBoost is the production model behind the web app.

![Model comparison](docs/xgboost_graph.png)

## The web app

A Flask app where a user registers/logs in, enters a vehicle's specifications, and
gets a predicted CO₂ figure plus a plain-language status (low / moderate / high).

| Prediction form | Result |
|---|---|
| ![Home](docs/home.PNG) | ![Prediction](docs/prediction_1.PNG) |

## Dataset

**Canada Fuel Consumption Ratings (2000–2022)** — open government data.
Features: model year, make, model, vehicle class, engine size, cylinders,
transmission, fuel type, city/highway/combined fuel consumption (L/100 km), and
combined MPG. Target: `CO2EMISSIONS` (g/km).

- Source: Government of Canada Open Data — *Fuel consumption ratings*
- Mirrored on Kaggle as “Fuel Consumption” datasets.

## Approach

1. **EDA** — distributions, emissions-per-year trends, categorical breakdowns.
2. **Preprocessing** — lowercase/clean columns, `LabelEncoder` for categoricals,
   `StandardScaler` for numerics.
3. **Modeling** — train/test split (80/20), compare XGBoost / SVM / LSTM / KNN
   (plus Decision Tree, AdaBoost, Gradient Boosting, Naive-Bayes baselines in the app).
4. **Serving** — XGBoost trained at app startup; single-row inference from form input,
   with unseen categories mapped to an `unknown` class.

See [`notebooks/vehicle_emissions.ipynb`](notebooks/vehicle_emissions.ipynb) for the
full analysis.

## Project structure

```
vehicle-co2-emission-prediction/
├── notebooks/vehicle_emissions.ipynb   # EDA → preprocessing → model comparison
├── app/                                # Flask web app
│   ├── app.py                          # routes + XGBoost inference (env-based config)
│   ├── db.sql                          # users table (hashed passwords)
│   ├── templates/  static/             # UI
├── models/                             # saved xgboost_model / label_encoders / scaler
├── data/Fuel_Consumption_2000-2022.csv # dataset (public)
├── docs/                               # architecture + screenshots
└── requirements.txt · .env.example · LICENSE
```

## Run it locally

```bash
# 1. install
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. notebook (analysis)
jupyter notebook notebooks/vehicle_emissions.ipynb

# 3. web app  (needs a local MySQL)
mysql -u root < app/db.sql           # creates the `fuel` db + users table
cp .env.example .env                 # set DB creds + a Flask secret
cd app && python app.py              # http://127.0.0.1:5000
```

## Tech stack

Python · pandas · NumPy · scikit-learn · XGBoost · (TensorFlow/Keras for the LSTM
baseline) · Flask · MySQL · Matplotlib / Seaborn / Plotly.

## Notes & hardening

This started as an academic submission and was cleaned up for publication:
- DB credentials moved to environment variables (`.env`, gitignored).
- User passwords are stored as **salted hashes** (`werkzeug.security`), not plaintext.
- The third-party reference paper is **not redistributed** here — see citation below.

## Reference

The project was inspired by published work on carbon-emission prediction
(Extreme Learning Machine + INFO algorithm). The paper itself is not included for
copyright reasons; please consult the original publication.

## License

[MIT](LICENSE) © 2025 Jawahar Naidu
