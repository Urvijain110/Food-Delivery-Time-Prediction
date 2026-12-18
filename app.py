from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
import pandas as pd
import os

app = Flask(__name__)

# Load model and feature names
model = None
feature_names = None

def load_model():
    global model, feature_names
    model_path = 'models/delivery_time_model.joblib'
    feature_names_path = 'models/feature_names.joblib'
    
    if os.path.exists(model_path) and os.path.exists(feature_names_path):
        model = joblib.load(model_path)
        feature_names = joblib.load(feature_names_path)
        print("Model and feature names loaded successfully!")
    else:
        print("Model not found. Please train the model first.")
        # Don't exit(1) here as it might break during deployment/testing
        # instead, handle missing model in the predict route

# Call load_model at the top level or early in the application lifecycle
load_model()

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if model is None or feature_names is None:
        return jsonify({
            'status': 'error',
            'message': 'Model not loaded. Please train the model first.'
        }), 500

    try:
        # Get form data
        data = request.get_json()
        
        # Extract hour from time string
        order_hour = int(data['order_time'].split(':')[0])
        
        # Prepare input data dictionary
        input_dict = {
            'distance_km': float(data['distance_km']),
            'prep_time': float(data['prep_time']),
            'order_time': order_hour,
            'day_of_week': int(data['day_of_week']),
            'vehicle_type': int(data['vehicle_type']),
            'weather_condition': int(data['weather_condition']),
            'num_items': int(data['num_items'])
        }
        
        # Create DataFrame to ensure feature names and order match training
        input_df = pd.DataFrame([input_dict])
        
        # Reorder columns just in case
        input_df = input_df[feature_names]
        
        # Make prediction
        prediction = model.predict(input_df)[0]
        
        # Round and ensure minimum time
        prediction = max(10, round(prediction, 1))
        
        return jsonify({
            'status': 'success',
            'prediction': f"{prediction} minutes"
        })
        
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 400

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)

