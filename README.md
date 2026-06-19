# Diabetes Prediction Web Application

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)
![Flask](https://img.shields.io/badge/Flask-3.0-green?logo=flask)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.5-orange)
![License](https://img.shields.io/badge/License-MIT-yellow)

A production-ready **AI-powered Diabetes Risk Prediction** web application built with **Python Flask** and **Machine Learning**. This project uses Logistic Regression trained on the Pima Indians Diabetes Dataset to predict diabetes risk and provide personalized health recommendations.

---

## Project Description

DiabetesAI is an end-to-end machine learning web application that allows users to input 8 clinical health parameters and receive an instant diabetes risk assessment. The application features a modern glassmorphism UI, interactive Chart.js visualizations, PDF report generation, and SQLite-based prediction history tracking.

Built as a portfolio project for AI & Machine Learning internships, demonstrating skills in data science, backend development, and frontend design.

---

## Features

- **ML-Powered Prediction** – Logistic Regression model with StandardScaler normalization
- **Exploratory Data Analysis** – Full EDA pipeline with visualizations (count plot, heatmap, histograms, boxplots)
- **Premium Healthcare UI** – Glassmorphism design, blue gradient theme, dark mode support
- **Interactive Results Dashboard** – Animated progress bars, probability cards, Chart.js doughnut chart
- **PDF Report Download** – Comprehensive prediction reports with health recommendations
- **Prediction History** – SQLite database stores all predictions with aggregate statistics
- **Form Validation** – Bootstrap 5 validation with min/max constraints
- **AI Loading Animation** – Smooth loading overlay during prediction
- **Responsive Design** – Mobile-friendly layout across all screen sizes
- **Deployment Ready** – Configured for Render with `render.yaml` and Gunicorn

---

## Technologies Used

| Category | Technologies |
|----------|-------------|
| **Frontend** | HTML5, CSS3, Bootstrap 5, JavaScript, Font Awesome, Chart.js |
| **Backend** | Python, Flask, Gunicorn |
| **Machine Learning** | Pandas, NumPy, Scikit-learn, Joblib, Matplotlib, Seaborn |
| **Database** | SQLite3 |
| **PDF Generation** | ReportLab |
| **Deployment** | Render |

---

## Folder Structure

```
Diabetes_Prediction/
│
├── app.py                  # Flask application with routes
├── train_model.py          # ML training pipeline
├── generate_assets.py      # Static image generator
├── requirements.txt        # Python dependencies
├── render.yaml             # Render deployment config
├── README.md
├── diabetes.csv            # Pima Indians Diabetes Dataset
├── diabetes_model.pkl      # Trained model (generated)
├── scaler.pkl              # Feature scaler (generated)
├── predictions.db          # SQLite database (generated)
│
├── templates/
│   ├── layout.html         # Base template
│   ├── index.html          # Home page with form
│   ├── result.html         # Prediction results
│   └── 404.html            # Error page
│
└── static/
    ├── css/
    │   ├── style.css       # Main styles
    │   └── animation.css   # Animations
    ├── js/
    │   ├── script.js       # Main JavaScript
    │   └── loading.js      # Loading animation
    ├── images/
    │   ├── doctor.png
    │   ├── hero.svg
    │   └── background.jpg
    └── plots/              # EDA visualizations (generated)
```

---

## Installation

### Prerequisites

- Python 3.11+
- pip

### Steps

1. **Clone the repository**

```bash
git clone https://github.com/yourusername/diabetes-prediction.git
cd diabetes-prediction
```

2. **Create a virtual environment**

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate
```

3. **Install dependencies**

```bash
pip install -r requirements.txt
```

4. **Generate static assets**

```bash
python generate_assets.py
```

5. **Train the ML model**

```bash
python train_model.py
```

This will:
- Perform EDA on `diabetes.csv`
- Clean data (replace zero values with median)
- Generate visualization plots in `static/plots/`
- Train Logistic Regression model
- Save `diabetes_model.pkl` and `scaler.pkl`

---

## How to Run

### Development Server

```bash
python app.py
```

Open your browser and navigate to: **http://localhost:5000**

### Production Server (Gunicorn)

```bash
gunicorn app:app
```

---

## Model Performance

| Metric | Value |
|--------|-------|
| Algorithm | Logistic Regression |
| Train/Test Split | 80% / 20% |
| Feature Scaling | StandardScaler |
| Accuracy | ~71% |
| ROC AUC | ~0.81 |
| Evaluation | Confusion Matrix, Classification Report, ROC AUC |

---

## Screenshots

> Add screenshots of your application here after running locally.

| Home Page | Prediction Form | Results Dashboard |
|-----------|----------------|-------------------|
| *Screenshot* | *Screenshot* | *Screenshot* |

---

## Deployment on Render

1. Push your code to a GitHub repository
2. Create a new **Web Service** on [Render](https://render.com)
3. Connect your GitHub repository
4. Render will auto-detect `render.yaml` or configure manually:
   - **Build Command:** `pip install -r requirements.txt && python train_model.py && python generate_assets.py`
   - **Start Command:** `gunicorn app:app`
   - **Environment:** Python 3.11
5. Deploy and access your live URL

---

## Future Scope

- Integrate additional ML models (Random Forest, XGBoost, Neural Networks)
- Model comparison and ensemble voting
- User authentication and personal health profiles
- REST API endpoints for mobile app integration
- Real-time model retraining pipeline
- Integration with wearable health devices
- Multi-language support
- Docker containerization

---

## Disclaimer

This application is for **educational and research purposes only**. It does not provide medical advice, diagnosis, or treatment. Always consult a qualified healthcare professional for medical decisions.

---

## License

This project is licensed under the **MIT License**.

---

## Author

**Your Name**

- GitHub: [@yourusername](https://github.com/yourusername)
- LinkedIn: [Your LinkedIn](https://linkedin.com/in/yourprofile)
- Email: your.email@example.com

---

<p align="center">Made with ❤️ for Healthcare AI</p>
