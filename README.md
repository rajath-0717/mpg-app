
# 🚗 Vehicle Mileage Prediction App

A simple, effective, and user‑friendly web application that predicts the **miles per gallon (MPG)** of a vehicle based on user input.  
Built with **Python (Flask)**, **scikit‑learn**, and a clean **HTML/CSS frontend**.  

The model is trained on the [MPG dataset](https://raw.githubusercontent.com/YBI-Foundation/Dataset/refs/heads/main/MPG.csv) from the YBI Foundation.

---

## ✨ Features
- Predicts vehicle mileage (MPG) from inputs like cylinders, displacement, horsepower, weight, acceleration, model year, and origin.
- Displays **model performance metrics** (R² score and Mean Absolute Error).
- Responsive and modern frontend built with HTML and CSS.
- Lightweight Flask backend for serving predictions.

---

## ⚙️ Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/<your-username>/mpg-app.git
   cd mpg-app
   ```

2. **Create a virtual environment (optional but recommended)**
   ```bash
   python -m venv venv
   source venv/bin/activate   # On Linux/Mac
   venv\Scripts\activate      # On Windows
   ```

3. **Install dependencies**
   ```bash
   pip install flask scikit-learn pandas numpy joblib
   ```

---

## 🧠 Train the Model
Run the training script to download the dataset, train the model, and save it:
```bash
python model/train_model.py
```
You’ll see metrics like R² and MAE printed in the terminal, and the model will be saved as `mpg_model.pkl`.

---

## 🚀 Run the App
Start the Flask server:
```bash
python app.py
```
Open your browser at **http://127.0.0.1:5000**.

---

## 🖥️ Usage
- Fill in the vehicle details in the form.
- Click **Predict MPG**.
- The app will display the estimated MPG along with the model’s performance metrics.

---

## 📊 Example Metrics
- **R² Score:** ~0.82  
- **Mean Absolute Error:** ~2.5 MPG  

*(Values may vary depending on training split.)*

---

## 🛡️ Notes
- Predictions are most reliable for vehicles similar to those in the dataset (model years ~1970–1982).
- Inputs outside realistic ranges may produce inaccurate results.

---
