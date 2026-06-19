"""
Diabetes Prediction Flask Application
-------------------------------------
Production-ready web app for diabetes risk prediction using
a trained Logistic Regression model.
"""

import io
import json
import os
import sqlite3
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from flask import (
    Flask,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    url_for,
)
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

# ---------------------------------------------------------------------------
# App Configuration
# ---------------------------------------------------------------------------
app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "diabetes-prediction-secret-key-2024")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "diabetes_model.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "scaler.pkl")
DB_PATH = os.path.join(BASE_DIR, "predictions.db")

FEATURE_COLUMNS = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]

# Patient demographic fields (separate from ML features)
PATIENT_FIELDS = [
    "patient_name",
    "patient_id",
    "gender",
    "date_of_birth",
    "phone",
    "email",
    "address",
]

REQUIRED_PATIENT_FIELDS = ["patient_name", "gender"]

# Valid input ranges for form validation
FIELD_LIMITS = {
    "Pregnancies": (0, 20),
    "Glucose": (0, 300),
    "BloodPressure": (0, 200),
    "SkinThickness": (0, 100),
    "Insulin": (0, 900),
    "BMI": (0, 70),
    "DiabetesPedigreeFunction": (0.0, 3.0),
    "Age": (1, 120),
}

# Health recommendations based on risk level
RECOMMENDATIONS = {
    "high": [
        "Consult a healthcare professional immediately for a comprehensive screening.",
        "Monitor blood glucose levels regularly (fasting and post-meal).",
        "Adopt a low-glycemic diet rich in vegetables, whole grains, and lean protein.",
        "Engage in at least 150 minutes of moderate exercise per week.",
        "Maintain a healthy weight and track your BMI monthly.",
        "Limit processed sugars, refined carbs, and sugary beverages.",
        "Manage stress through mindfulness, yoga, or meditation.",
        "Get adequate sleep (7–9 hours per night).",
    ],
    "low": [
        "Continue maintaining a balanced, nutritious diet.",
        "Stay physically active with regular exercise (30 min/day).",
        "Schedule annual health check-ups and glucose screenings.",
        "Stay hydrated and limit alcohol consumption.",
        "Maintain a healthy body weight and monitor BMI.",
        "Avoid smoking and limit processed food intake.",
        "Manage stress effectively and prioritize mental well-being.",
        "Educate yourself about diabetes prevention strategies.",
    ],
}


# ---------------------------------------------------------------------------
# Database Helpers
# ---------------------------------------------------------------------------
def init_db() -> None:
    """Initialize SQLite database for prediction history."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_name TEXT,
            patient_id TEXT,
            gender TEXT,
            date_of_birth TEXT,
            phone TEXT,
            email TEXT,
            address TEXT,
            pregnancies INTEGER,
            glucose REAL,
            blood_pressure REAL,
            skin_thickness REAL,
            insulin REAL,
            bmi REAL,
            diabetes_pedigree REAL,
            age INTEGER,
            prediction INTEGER,
            probability REAL,
            confidence REAL,
            risk_level TEXT,
            created_at TEXT
        )
        """
    )
    conn.commit()
    _migrate_db(conn)
    conn.close()


def _migrate_db(conn: sqlite3.Connection) -> None:
    """Add patient detail columns to existing databases."""
    cursor = conn.cursor()
    cursor.execute("PRAGMA table_info(predictions)")
    existing = {row[1] for row in cursor.fetchall()}

    new_columns = {
        "patient_name": "TEXT",
        "patient_id": "TEXT",
        "gender": "TEXT",
        "date_of_birth": "TEXT",
        "phone": "TEXT",
        "email": "TEXT",
        "address": "TEXT",
    }

    for column, col_type in new_columns.items():
        if column not in existing:
            cursor.execute(f"ALTER TABLE predictions ADD COLUMN {column} {col_type}")

    conn.commit()


def generate_patient_id() -> str:
    """Generate a unique patient reference ID."""
    timestamp = datetime.now().strftime("%Y%m%d")
    suffix = datetime.now().strftime("%H%M%S")
    return f"PAT-{timestamp}-{suffix}"


def extract_patient_data(form) -> dict:
    """Extract and normalize patient detail fields from the form."""
    patient = {field: (form.get(field) or "").strip() for field in PATIENT_FIELDS}

    if not patient["patient_id"]:
        patient["patient_id"] = generate_patient_id()

    return patient


def validate_patient_details(patient: dict) -> tuple:
    """Validate required patient fields. Returns (is_valid, error_message)."""
    for field in REQUIRED_PATIENT_FIELDS:
        if not patient.get(field):
            label = field.replace("_", " ").title()
            return False, f"{label} is required."

    if patient.get("email") and "@" not in patient["email"]:
        return False, "Please enter a valid email address."

    if patient.get("phone") and len(patient["phone"]) < 7:
        return False, "Please enter a valid phone number."

    valid_genders = {"male", "female", "other"}
    if patient.get("gender", "").lower() not in valid_genders:
        return False, "Please select a valid gender."

    return True, ""


def row_to_result(row: sqlite3.Row) -> dict:
    """Convert a database row into a result dictionary for templates/PDF."""
    risk_level = row["risk_level"]
    return {
        "record_id": row["id"],
        "prediction": row["prediction"],
        "probability": row["probability"],
        "confidence": row["confidence"],
        "risk_level": risk_level,
        "risk_label": "High Risk" if row["prediction"] == 1 else "Low Risk",
        "recommendations": RECOMMENDATIONS[risk_level],
        "patient": {
            "patient_name": row["patient_name"] or "N/A",
            "patient_id": row["patient_id"] or "N/A",
            "gender": row["gender"] or "N/A",
            "date_of_birth": row["date_of_birth"] or "N/A",
            "phone": row["phone"] or "N/A",
            "email": row["email"] or "N/A",
            "address": row["address"] or "N/A",
        },
        "inputs": {
            "Pregnancies": row["pregnancies"],
            "Glucose": row["glucose"],
            "BloodPressure": row["blood_pressure"],
            "SkinThickness": row["skin_thickness"],
            "Insulin": row["insulin"],
            "BMI": row["bmi"],
            "DiabetesPedigreeFunction": row["diabetes_pedigree"],
            "Age": row["age"],
        },
    }


def save_prediction(clinical_data: dict, patient: dict, result: dict) -> int:
    """Save a prediction record to the database."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        """
        INSERT INTO predictions
        (patient_name, patient_id, gender, date_of_birth, phone, email, address,
         pregnancies, glucose, blood_pressure, skin_thickness, insulin,
         bmi, diabetes_pedigree, age, prediction, probability,
         confidence, risk_level, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            patient["patient_name"],
            patient["patient_id"],
            patient["gender"],
            patient["date_of_birth"],
            patient["phone"],
            patient["email"],
            patient["address"],
            clinical_data["Pregnancies"],
            clinical_data["Glucose"],
            clinical_data["BloodPressure"],
            clinical_data["SkinThickness"],
            clinical_data["Insulin"],
            clinical_data["BMI"],
            clinical_data["DiabetesPedigreeFunction"],
            clinical_data["Age"],
            result["prediction"],
            result["probability"],
            result["confidence"],
            result["risk_level"],
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        ),
    )
    record_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return record_id


def get_prediction_stats() -> dict:
    """Return aggregate statistics from prediction history."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) FROM predictions")
    total = cursor.fetchone()[0]
    cursor.execute("SELECT COUNT(*) FROM predictions WHERE prediction = 1")
    high_risk = cursor.fetchone()[0]
    cursor.execute("SELECT AVG(confidence) FROM predictions")
    avg_confidence = cursor.fetchone()[0] or 0
    conn.close()
    return {
        "total_predictions": total,
        "high_risk_count": high_risk,
        "low_risk_count": total - high_risk,
        "avg_confidence": round(avg_confidence, 1),
    }


# ---------------------------------------------------------------------------
# Model Helpers
# ---------------------------------------------------------------------------
def load_model_artifacts():
    """Load trained model and scaler from disk."""
    if not os.path.exists(MODEL_PATH) or not os.path.exists(SCALER_PATH):
        return None, None
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler


def validate_inputs(form_data: dict) -> tuple:
    """
    Validate form inputs against field limits.
    Returns (is_valid, error_message).
    """
    for field in FEATURE_COLUMNS:
        value = form_data.get(field)
        if value is None or value == "":
            return False, f"{field} is required."

        try:
            value = float(value)
        except ValueError:
            return False, f"{field} must be a valid number."

        min_val, max_val = FIELD_LIMITS[field]
        if value < min_val or value > max_val:
            return False, f"{field} must be between {min_val} and {max_val}."

    return True, ""


def make_prediction(form_data: dict) -> dict:
    """
    Scale input features and return prediction results.
    """
    model, scaler = load_model_artifacts()
    if model is None or scaler is None:
        raise RuntimeError(
            "Model not found. Please run 'python train_model.py' first."
        )

    # Build feature array
    features = [float(form_data[col]) for col in FEATURE_COLUMNS]
    X = np.array(features).reshape(1, -1)
    X_scaled = scaler.transform(X)

    # Predict
    prediction = int(model.predict(X_scaled)[0])
    probabilities = model.predict_proba(X_scaled)[0]
    probability = float(probabilities[1])  # P(diabetes)
    confidence = float(max(probabilities)) * 100

    risk_level = "high" if prediction == 1 else "low"
    risk_label = "High Risk" if prediction == 1 else "Low Risk"

    return {
        "prediction": prediction,
        "probability": round(probability * 100, 2),
        "confidence": round(confidence, 2),
        "risk_level": risk_level,
        "risk_label": risk_label,
        "recommendations": RECOMMENDATIONS[risk_level],
        "inputs": {col: float(form_data[col]) for col in FEATURE_COLUMNS},
        "patient": form_data.get("_patient", {}),
    }


def _build_pdf_table(headers: list, rows: list) -> Table:
    """Build a styled PDF table."""
    table_data = [headers] + rows
    table = Table(table_data, colWidths=[3.2 * inch, 2.3 * inch])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2563eb")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 10),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f0f7ff")]),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("PADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    return table


def generate_pdf_report(result: dict, record_id: int) -> io.BytesIO:
    """Generate a PDF prediction report."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter, topMargin=0.75 * inch)
    styles = getSampleStyleSheet()
    story = []

    title_style = ParagraphStyle(
        "CustomTitle",
        parent=styles["Heading1"],
        fontSize=22,
        textColor=colors.HexColor("#1a3a5c"),
        spaceAfter=20,
    )
    heading_style = ParagraphStyle(
        "CustomHeading",
        parent=styles["Heading2"],
        fontSize=14,
        textColor=colors.HexColor("#2563eb"),
        spaceAfter=10,
    )

    story.append(Paragraph("Diabetes Risk Prediction Report", title_style))
    story.append(
        Paragraph(
            f"Generated: {datetime.now().strftime('%B %d, %Y at %I:%M %p')}",
            styles["Normal"],
        )
    )
    story.append(Paragraph(f"Report ID: #{record_id}", styles["Normal"]))
    story.append(Spacer(1, 20))

    # Patient details
    patient = result.get("patient", {})
    story.append(Paragraph("Patient Details", heading_style))
    patient_rows = [
        ["Full Name", patient.get("patient_name", "N/A")],
        ["Patient ID", patient.get("patient_id", "N/A")],
        ["Gender", patient.get("gender", "N/A")],
        ["Date of Birth", patient.get("date_of_birth", "N/A")],
        ["Phone", patient.get("phone", "N/A")],
        ["Email", patient.get("email", "N/A")],
        ["Address", patient.get("address", "N/A")],
    ]
    story.append(_build_pdf_table(["Field", "Value"], patient_rows))
    story.append(Spacer(1, 20))

    # Prediction summary
    story.append(Paragraph("Prediction Summary", heading_style))
    risk_color = "#dc2626" if result["risk_level"] == "high" else "#16a34a"
    story.append(
        Paragraph(
            f'<b>Risk Level:</b> <font color="{risk_color}">{result["risk_label"]}</font>',
            styles["Normal"],
        )
    )
    story.append(
        Paragraph(
            f"<b>Confidence Score:</b> {result['confidence']}%",
            styles["Normal"],
        )
    )
    story.append(
        Paragraph(
            f"<b>Diabetes Probability:</b> {result['probability']}%",
            styles["Normal"],
        )
    )
    story.append(Spacer(1, 20))

    # Clinical input values table
    story.append(Paragraph("Clinical Parameters", heading_style))
    table_data = []
    labels = {
        "Pregnancies": "Pregnancies",
        "Glucose": "Glucose (mg/dL)",
        "BloodPressure": "Blood Pressure (mmHg)",
        "SkinThickness": "Skin Thickness (mm)",
        "Insulin": "Insulin (mu U/ml)",
        "BMI": "BMI",
        "DiabetesPedigreeFunction": "Diabetes Pedigree Function",
        "Age": "Age (years)",
    }
    for key, label in labels.items():
        table_data.append([label, str(result["inputs"][key])])

    story.append(_build_pdf_table(["Parameter", "Value"], table_data))
    story.append(Spacer(1, 20))

    # Recommendations
    story.append(Paragraph("Health Recommendations", heading_style))
    for rec in result["recommendations"]:
        story.append(Paragraph(f"• {rec}", styles["Normal"]))
        story.append(Spacer(1, 4))

    story.append(Spacer(1, 30))
    story.append(
        Paragraph(
            "<i>Disclaimer: This tool is for educational purposes only and "
            "does not replace professional medical advice.</i>",
            styles["Italic"],
        )
    )

    doc.build(story)
    buffer.seek(0)
    return buffer


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
def get_model_accuracy() -> float:
    """Load model accuracy from metrics file or return default."""
    metrics_path = os.path.join(BASE_DIR, "model_metrics.json")
    if os.path.exists(metrics_path):
        with open(metrics_path, "r", encoding="utf-8") as f:
            return round(json.load(f).get("accuracy", 0) * 100, 1)
    return 70.8


@app.route("/")
def index():
    """Home page with prediction form and statistics."""
    stats = get_prediction_stats()
    return render_template(
        "index.html",
        stats=stats,
        model_accuracy=get_model_accuracy(),
        field_limits=FIELD_LIMITS,
    )


@app.route("/predict", methods=["POST"])
def predict():
    """Handle prediction form submission."""
    try:
        clinical_data = {col: request.form.get(col) for col in FEATURE_COLUMNS}
        patient_data = extract_patient_data(request.form)

        # Validate patient details
        is_valid, error_msg = validate_patient_details(patient_data)
        if not is_valid:
            flash(error_msg, "danger")
            return redirect(url_for("index"))

        # Validate clinical inputs
        is_valid, error_msg = validate_inputs(clinical_data)
        if not is_valid:
            flash(error_msg, "danger")
            return redirect(url_for("index"))

        # Make prediction
        result = make_prediction(clinical_data)
        result["patient"] = patient_data

        # Save to database
        record_id = save_prediction(clinical_data, patient_data, result)
        result["record_id"] = record_id

        return render_template("result.html", result=result)

    except RuntimeError as e:
        flash(str(e), "danger")
        return redirect(url_for("index"))
    except Exception as e:
        flash(f"An unexpected error occurred: {str(e)}", "danger")
        return redirect(url_for("index"))


@app.route("/download-pdf/<int:record_id>")
def download_pdf(record_id: int):
    """Download PDF report for a specific prediction."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM predictions WHERE id = ?", (record_id,))
    row = cursor.fetchone()
    conn.close()

    if not row:
        flash("Report not found.", "danger")
        return redirect(url_for("index"))

    result = row_to_result(row)
    patient_name = result["patient"]["patient_name"].replace(" ", "_")
    pdf_buffer = generate_pdf_report(result, record_id)
    return send_file(
        pdf_buffer,
        as_attachment=True,
        download_name=f"diabetes_report_{patient_name}_{record_id}.pdf",
        mimetype="application/pdf",
    )


@app.route("/api/stats")
def api_stats():
    """JSON endpoint for live statistics."""
    return jsonify(get_prediction_stats())


@app.errorhandler(404)
def page_not_found(e):
    """Custom 404 page."""
    return render_template("404.html"), 404


@app.errorhandler(500)
def internal_error(e):
    """Handle internal server errors."""
    flash("Internal server error. Please try again later.", "danger")
    return redirect(url_for("index"))


# ---------------------------------------------------------------------------
# Application Entry Point
# ---------------------------------------------------------------------------
init_db()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_ENV", "development") == "development"
    app.run(host="0.0.0.0", port=port, debug=debug)
