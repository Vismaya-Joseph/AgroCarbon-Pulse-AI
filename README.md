# 🌾 AgroCarbon Pulse AI
### Kerala Farming Intelligence Platform

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-Cloud-red.svg)
![ML](https://img.shields.io/badge/ML-Random%20Forest-green.svg)
![Database](https://img.shields.io/badge/Database-Supabase%20PostgreSQL-lightblue.svg)

## 📌 About The Project

AgroCarbon Pulse AI is an agricultural intelligence platform designed specifically for Kerala farmers. It uses machine learning to provide crop recommendations, price predictions, and weather-based farming insights — helping farmers make smarter, data-driven decisions.

## ✨ Features

- 🌱 **Crop Recommendation** — suggests the best crops based on soil and weather conditions
- 💰 **Price Prediction** — predicts market prices for crops using ML models
- 🌤️ **Weather Integration** — real-time weather data via OpenWeatherMap API
- 📊 **Carbon Tracking** — monitors carbon footprint of farming activities
- 🗄️ **Cloud Database** — powered by Supabase PostgreSQL for reliable data storage

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Web application framework |
| Scikit-learn (Random Forest) | Machine learning models |
| Supabase PostgreSQL | Cloud database |
| OpenWeatherMap API | Real-time weather data |
| Streamlit Community Cloud | Deployment platform |

## 🚀 Live Demo

[Click here to view the live app](https://your-streamlit-app-link.streamlit.app)

## 📂 Project Structure

```
AgroCarbon-Pulse-AI/
│
├── app.py                 # Main Streamlit application
├── train_model.py         # ML model training script
├── weather.py             # Weather API integration
├── crop_models.pkl        # Trained crop recommendation model
├── ml_price_model.pkl     # Trained price prediction model
├── requirements.txt       # Python dependencies
└── .streamlit/            # Streamlit configuration
```

## ⚙️ How to Run Locally

```bash
# Clone the repository
git clone https://github.com/Vismaya-Joseph/AgroCarbon-Pulse-AI.git

# Navigate to project folder
cd AgroCarbon-Pulse-AI

# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app.py
```

## 🤖 Machine Learning Models

- **Algorithm:** Random Forest Classifier & Regressor
- **Crop Recommendation:** Trained on soil nutrients, temperature, humidity, and rainfall data
- **Price Prediction:** Trained on historical market price data for Kerala crops


## 📄 License

This project is open source and available under the [MIT License](LICENSE).
