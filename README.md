# Food Delivery Time Prediction

This project predicts food delivery times based on various parameters using a machine learning model. The application provides a user-friendly web interface to input order details and get delivery time predictions.

## Features

- Predicts delivery time based on multiple factors
- User-friendly web interface
- Responsive design that works on all devices
- Sample data generation for demonstration

## Prerequisites

- Python 3.8+
- pip (Python package manager)

## Installation

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd food_delivery_time_prediction
   ```

2. Create a virtual environment (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: .\venv\Scripts\activate
   ```

3. Install the required packages:
   ```bash
   pip install -r requirements.txt
   ```

## Running the Application

1. First, train the model:
   ```bash
   python train_model.py
   ```

2. Start the Flask web application:
   ```bash
   python app.py
   ```

3. Open your web browser and navigate to:
   ```
   http://localhost:5000
   ```

## Usage

1. Fill in the form with the order details:
   - Distance (in kilometers)
   - Estimated preparation time (in minutes)
   - Order time
   - Day of the week
   - Delivery vehicle type
   - Current weather condition
   - Number of items in the order

2. Click "Predict Delivery Time" to see the estimated delivery time.

## Model Details

The model uses a Random Forest Regressor trained on synthetic data. The following features are used for prediction:

- Distance (km)
- Preparation time (minutes)
- Order time (hour of day)
- Day of week (0-6, where 0 is Monday)
- Vehicle type (0=bike, 1=car, 2=scooter)
- Weather condition (0=clear, 1=rainy, 2=extreme)
- Number of items

## Google Colab

You can also run this project in Google Colab. Here's how:

1. Open [Google Colab](https://colab.research.google.com/)
2. Upload the project files to your Google Drive
3. Mount your Google Drive in Colab:
   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   %cd /content/drive/MyDrive/path/to/food_delivery_time_prediction
   ```
4. Install required packages:
   ```python
   !pip install -r requirements.txt
   ```
5. Run the training and start the Flask app:
   ```python
   !python train_model.py
   !python app.py
   ```
6. Click on the generated URL to access the web interface.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
