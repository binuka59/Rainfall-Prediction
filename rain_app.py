# app.py
from flask import Flask, render_template, request
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler


app = Flask(__name__)

df = pd.read_csv("train.csv")

X = df[['day', 'pressure', 'maxtemp', 'temparature', 'mintemp',
        'dewpoint', 'humidity', 'cloud', 'sunshine', 'winddirection', 'windspeed']]
y = df['rainfall']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

model = SVR()
model.fit(X_scaled, y)

# Save both
with open("rainfall.pkl", "wb") as f:
    pickle.dump((model, scaler), f)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Collect inputs
        features = [
            float(request.form['day']),
            float(request.form['pressure']),
            float(request.form['maxtemp']),
            float(request.form['temparature']),
            float(request.form['mintemp']),
            float(request.form['dewpoint']),
            float(request.form['humidity']),
            float(request.form['cloud']),
            float(request.form['sunshine']),
            float(request.form['winddirection']),
            float(request.form['windspeed']),
        ]

        # Scale and predict
        features_scaled = scaler.transform([features])
        prediction = model.predict(features_scaled)[0]
        

        return render_template('index.html', prediction_text=f" Predicted Rainfall: {prediction:.2f} mm")

    except Exception as e:
        return render_template('index.html', prediction_text=f" Error: {str(e)}")

if __name__ == '__main__':
    app.run(debug=True)
