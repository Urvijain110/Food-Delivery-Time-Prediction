import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import joblib
import os

def generate_sample_data():
    """Generate sample data for demonstration with realistic formulas"""
    np.random.seed(42)
    n_samples = 2000  # Increased samples for better accuracy
    
    data = {
        'distance_km': np.random.uniform(0.5, 15, n_samples),
        'prep_time': np.random.randint(5, 45, n_samples),
        'order_time': np.random.randint(0, 24, n_samples),  # 24-hour format
        'day_of_week': np.random.randint(0, 7, n_samples),
        'vehicle_type': np.random.choice([0, 1, 2], n_samples),  # 0=bike, 1=car, 2=scooter
        'weather_condition': np.random.choice([0, 1, 2], n_samples),  # 0=clear, 1=rainy, 2=extreme
        'num_items': np.random.randint(1, 8, n_samples)
    }
    
    # Realistic travel time calculation (minutes per km)
    # 0 (bike): 4 min/km, 1 (car): 3 min/km (traffic), 2 (scooter): 3.5 min/km
    travel_factors = np.array([4.0, 3.0, 3.5])
    
    # Base delivery time = prep_time + (distance * travel_factor)
    base_travel_time = data['distance_km'] * [travel_factors[v] for v in data['vehicle_type']]
    
    data['delivery_time'] = (
        data['prep_time'] +  # The food must be prepared first
        base_travel_time +   # Time to travel
        np.where((data['order_time'] >= 12) & (data['order_time'] <= 14), 10, 0) + # Lunch rush
        np.where((data['order_time'] >= 18) & (data['order_time'] <= 21), 15, 0) + # Dinner rush
        np.where(data['day_of_week'] >= 5, 5, 0) + # Weekend traffic
        data['weather_condition'] * 8 + # Weather impact (0=0, 1=8, 2=16 mins)
        data['num_items'] * 2 # Packaging time per item
    )
    
    # Add some random noise (traffic/accidents/etc)
    data['delivery_time'] += np.random.normal(0, 3, n_samples)
    data['delivery_time'] = np.maximum(data['prep_time'] + 5, data['delivery_time'])
    
    return pd.DataFrame(data)


def train_model():
    """Train and save the delivery time prediction model"""
    # Generate or load your dataset here
    # df = pd.read_csv('your_dataset.csv')
    df = generate_sample_data()
    
    # Features and target
    X = df.drop('delivery_time', axis=1)
    y = df['delivery_time']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Train model
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # Calculate and print model score
    train_score = model.score(X_train, y_train)
    test_score = model.score(X_test, y_test)
    print(f"Training R² score: {train_score:.4f}")
    print(f"Testing R² score: {test_score:.4f}")
    
    # Save model and scaler
    os.makedirs('models', exist_ok=True)
    joblib.dump(model, 'models/delivery_time_model.joblib')
    
    # Save feature names for later use
    feature_names = list(X.columns)
    joblib.dump(feature_names, 'models/feature_names.joblib')
    
    return model

if __name__ == "__main__":
    print("Training delivery time prediction model...")
    model = train_model()
    print("Model training completed and saved to 'models/' directory.")
