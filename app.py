"""Local F1 sensor dashboard with a clearly labeled synthetic-data model."""

import csv
import io
import os
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, render_template, request, send_file
from sklearn.ensemble import RandomForestClassifier

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024
DATABASE_PATH = Path(
    os.environ.get(
        "F1_DASHBOARD_DATABASE",
        str(Path(app.instance_path) / "f1_dashboard.sqlite3"),
    )
).resolve()
FEATURES = ("rpm", "engine_temp", "oil_pressure", "brake_temp", "tire_wear")
SENSOR_LIMITS = {
    "rpm": (0, 20_000),
    "engine_temp": (0, 250),
    "oil_pressure": (0, 15),
    "brake_temp": (0, 1_500),
    "tire_wear": (0, 100),
}
TRACK_CONDITIONS = {"dry", "damp", "wet"}


def failure_score(values):
    """Return the transparent synthetic label score used to train the demo model."""
    rpm, engine_temp, oil_pressure, brake_temp, tire_wear = values
    return (
        max((rpm - 11_500) / 3_500, 0) * 0.12
        + max((engine_temp - 100) / 40, 0) * 0.34
        + max((2.5 - oil_pressure) / 2.5, 0) * 0.30
        + max((brake_temp - 650) / 600, 0) * 0.15
        + max((tire_wear - 65) / 35, 0) * 0.09
    )


@lru_cache(maxsize=1)
def get_failure_model():
    """Fit a demo classifier from reproducible, rule-labeled sensor examples."""
    rng = np.random.default_rng(42)
    samples = np.column_stack(
        (
            rng.uniform(8_000, 16_000, 5_000),
            rng.uniform(80, 145, 5_000),
            rng.uniform(0.8, 5, 5_000),
            rng.uniform(250, 1_200, 5_000),
            rng.uniform(0, 100, 5_000),
        )
    )
    labels = np.fromiter(
        (failure_score(row) >= 0.48 for row in samples), dtype=np.int8
    )
    model = RandomForestClassifier(
        n_estimators=80,
        max_depth=9,
        min_samples_leaf=3,
        class_weight="balanced",
        random_state=42,
        n_jobs=1,
    )
    model.fit(samples, labels)
    return model


def validate_record(payload):
    if not isinstance(payload, dict):
        raise ValueError("Data sensor harus berupa objek.")

    record = {}
    for name, (minimum, maximum) in SENSOR_LIMITS.items():
        raw_value = payload.get(name)
        if isinstance(raw_value, bool):
            raise ValueError(f"Nilai {name} wajib berupa angka.")
        try:
            value = float(raw_value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Nilai {name} wajib berupa angka.") from exc
        if not np.isfinite(value) or not minimum <= value <= maximum:
            raise ValueError(
                f"{name} harus berada di antara {minimum} dan {maximum}."
            )
        record[name] = value

    raw_lap = payload.get("lap", 1)
    try:
        lap_value = float(raw_lap)
    except (TypeError, ValueError) as exc:
        raise ValueError("Lap harus berupa bilangan bulat.") from exc
    if isinstance(raw_lap, bool) or not np.isfinite(lap_value) or not lap_value.is_integer():
        raise ValueError("Lap harus berupa bilangan bulat.")
    lap = int(lap_value)
    if not 1 <= lap <= 300:
        raise ValueError("Lap harus berada di antara 1 dan 300.")

    condition = str(payload.get("track_condition", "dry")).strip().lower()
    if condition not in TRACK_CONDITIONS:
        raise ValueError("Kondisi lintasan harus dry, damp, atau wet.")

    record["driver"] = str(payload.get("driver", "Demo Driver")).strip()[:80]
    record["car"] = str(payload.get("car", "F1-01")).strip()[:40]
    record["lap"] = lap
    record["track_condition"] = condition
    if not record["driver"] or not record["car"]:
        raise ValueError("Nama pembalap dan mobil tidak boleh kosong.")
    return record


def recommend_pit_stop(record):
    wear = record["tire_wear"]
    brake_temp = record["brake_temp"]
    condition = record["track_condition"]

    if condition == "wet":
        compound = "Wet"
    elif condition == "damp":
        compound = "Intermediate"
    elif wear >= 75:
        compound = "Hard"
    elif wear >= 45:
        compound = "Medium"
    else:
        compound = "Soft"

    if wear >= 80 or brake_temp >= 1_000:
        urgency = "PIT SEKARANG"
        reason = "Keausan ban atau suhu rem mencapai batas tinggi."
    elif wear >= 60 or brake_temp >= 850:
        urgency = "PIT LAP BERIKUTNYA"
        reason = "Pantau degradasi ban dan siapkan pit stop."
    else:
        urgency = "LANJUTKAN"
        reason = "Ban dan suhu rem masih dalam rentang pemantauan."

    return {
        "compound": compound,
        "urgency": urgency,
        "reason": reason,
    }


def likely_component(record):
    scores = {
        "Mesin": max((record["engine_temp"] - 100) / 40, 0)
        + max((record["rpm"] - 11_500) / 3_500, 0),
        "Sistem pelumasan": max((2.5 - record["oil_pressure"]) / 2.5, 0),
        "Rem": max((record["brake_temp"] - 650) / 600, 0),
        "Ban": max((record["tire_wear"] - 65) / 35, 0),
    }
    return max(scores, key=scores.get)


def analyze_record(record):
    values = [record[name] for name in FEATURES]
    failure_probability = float(get_failure_model().predict_proba([values])[0, 1])
    risk_level = (
        "tinggi"
        if failure_probability >= 0.65
        else "sedang"
        if failure_probability >= 0.35
        else "rendah"
    )
    return {
        "failure_probability": round(failure_probability * 100, 1),
        "risk_level": risk_level,
        "prediction": (
            "Potensi kegagalan terdeteksi"
            if failure_probability >= 0.5
            else "Tidak ada indikasi kuat"
        ),
        "likely_component": likely_component(record),
        "recommendation": recommend_pit_stop(record),
    }


def connect_db():
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def insert_record(connection, payload, source):
    record = validate_record(payload)
    analysis = analyze_record(record)
    values = (
        datetime.now(timezone.utc).isoformat(timespec="seconds"),
        record["driver"],
        record["car"],
        record["lap"],
        *(record[name] for name in FEATURES),
        record["track_condition"],
        analysis["failure_probability"],
        analysis["risk_level"],
        analysis["prediction"],
        analysis["likely_component"],
        analysis["recommendation"]["compound"],
        analysis["recommendation"]["urgency"],
        analysis["recommendation"]["reason"],
        source,
    )
    cursor = connection.execute(
        """INSERT INTO sensor_records
        (recorded_at, driver, car, lap, rpm, engine_temp, oil_pressure,
         brake_temp, tire_wear, track_condition, failure_probability,
         risk_level, prediction, likely_component, tire_recommendation,
         pit_urgency, pit_reason, source)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        values,
    )
    return get_record(connection, cursor.lastrowid)


def get_record(connection, record_id):
    row = connection.execute(
        "SELECT * FROM sensor_records WHERE id = ?", (record_id,)
    ).fetchone()
    if row is None:
        return None
    return serialize_record(row)


def serialize_record(row):
    result = dict(row)
    result["recommendation"] = {
        "compound": result["tire_recommendation"],
        "urgency": result["pit_urgency"],
        "reason": result["pit_reason"],
    }
    return result


def seed_demo_records(connection):
    rng = np.random.default_rng(7)
    for index in range(30):
        scenario = index % 6
        if scenario == 0:
            rpm, engine, oil, brake, wear = (
                rng.uniform(13_000, 15_500),
                rng.uniform(118, 140),
                rng.uniform(1.0, 2.5),
                rng.uniform(800, 1_150),
                rng.uniform(70, 98),
            )
        elif scenario == 1:
            rpm, engine, oil, brake, wear = (
                rng.uniform(11_000, 14_000),
                rng.uniform(105, 125),
                rng.uniform(1.5, 3.0),
                rng.uniform(650, 950),
                rng.uniform(45, 78),
            )
        else:
            rpm, engine, oil, brake, wear = (
                rng.uniform(9_000, 14_000),
                rng.uniform(88, 112),
                rng.uniform(2.3, 4.8),
                rng.uniform(350, 780),
                rng.uniform(10, 60),
            )
        insert_record(
            connection,
            {
                "driver": f"Demo Driver {index % 3 + 1}",
                "car": f"F1-{index % 2 + 1:02d}",
                "lap": index + 1,
                "rpm": round(rpm, 1),
                "engine_temp": round(engine, 1),
                "oil_pressure": round(oil, 2),
                "brake_temp": round(brake, 1),
                "tire_wear": round(wear, 1),
                "track_condition": ("dry", "damp", "wet")[index % 3],
            },
            "synthetic",
        )


def initialize_database():
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with closing(connect_db()) as connection:
        connection.execute(
            """CREATE TABLE IF NOT EXISTS sensor_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                recorded_at TEXT NOT NULL,
                driver TEXT NOT NULL,
                car TEXT NOT NULL,
                lap INTEGER NOT NULL,
                rpm REAL NOT NULL,
                engine_temp REAL NOT NULL,
                oil_pressure REAL NOT NULL,
                brake_temp REAL NOT NULL,
                tire_wear REAL NOT NULL,
                track_condition TEXT NOT NULL,
                failure_probability REAL NOT NULL,
                risk_level TEXT NOT NULL,
                prediction TEXT NOT NULL,
                likely_component TEXT NOT NULL,
                tire_recommendation TEXT NOT NULL,
                pit_urgency TEXT NOT NULL,
                pit_reason TEXT NOT NULL,
                source TEXT NOT NULL
            )"""
        )
        connection.commit()
        count = connection.execute(
            "SELECT COUNT(*) FROM sensor_records"
        ).fetchone()[0]
        if count == 0:
            with connection:
                seed_demo_records(connection)


initialize_database()


@app.route("/")
def index():
    return render_template("index.html")


@app.get("/api/status")
def api_status():
    model = get_failure_model()
    with closing(connect_db()) as connection:
        summary = connection.execute(
            """SELECT COUNT(*) AS total,
                SUM(CASE WHEN risk_level = 'tinggi' THEN 1 ELSE 0 END) AS high_risk,
                SUM(CASE WHEN source = 'synthetic' THEN 1 ELSE 0 END) AS demo_rows,
                SUM(CASE WHEN pit_urgency != 'LANJUTKAN' THEN 1 ELSE 0 END) AS pit_alerts
                FROM sensor_records"""
        ).fetchone()
    return jsonify(
        {
            "total_records": summary["total"],
            "high_risk_records": summary["high_risk"] or 0,
            "demo_records": summary["demo_rows"] or 0,
            "pit_alert_records": summary["pit_alerts"] or 0,
            "model_notice": "Model edukasi dilatih menggunakan data sintetis, bukan telemetri F1 nyata.",
            "feature_importance": {
                name: round(float(score), 4)
                for name, score in zip(FEATURES, model.feature_importances_)
            },
        }
    )


@app.post("/api/analyze")
def api_analyze():
    try:
        record = validate_record(request.get_json(silent=True))
    except ValueError as error:
        return jsonify({"error": str(error)}), 400
    return jsonify({"analysis": analyze_record(record)})


@app.get("/api/records")
def api_records():
    with closing(connect_db()) as connection:
        rows = connection.execute(
            "SELECT * FROM sensor_records ORDER BY id DESC LIMIT 200"
        ).fetchall()
        total = connection.execute(
            "SELECT COUNT(*) FROM sensor_records"
        ).fetchone()[0]
    return jsonify({"records": [serialize_record(row) for row in rows], "total": total})


@app.post("/api/records")
def api_create_record():
    payload = request.get_json(silent=True)
    try:
        with closing(connect_db()) as connection, connection:
            record = insert_record(connection, payload, "manual")
    except ValueError as error:
        return jsonify({"error": str(error)}), 400
    return jsonify({"record": record}), 201


@app.put("/api/records/<int:record_id>")
def api_update_record(record_id):
    payload = request.get_json(silent=True)
    try:
        record = validate_record(payload)
        analysis = analyze_record(record)
        with closing(connect_db()) as connection, connection:
            cursor = connection.execute(
                """UPDATE sensor_records SET
                    driver = ?, car = ?, lap = ?, rpm = ?, engine_temp = ?,
                    oil_pressure = ?, brake_temp = ?, tire_wear = ?,
                    track_condition = ?, failure_probability = ?, risk_level = ?,
                    prediction = ?, likely_component = ?, tire_recommendation = ?,
                    pit_urgency = ?, pit_reason = ?
                    WHERE id = ?""",
                (
                    record["driver"],
                    record["car"],
                    record["lap"],
                    *(record[name] for name in FEATURES),
                    record["track_condition"],
                    analysis["failure_probability"],
                    analysis["risk_level"],
                    analysis["prediction"],
                    analysis["likely_component"],
                    analysis["recommendation"]["compound"],
                    analysis["recommendation"]["urgency"],
                    analysis["recommendation"]["reason"],
                    record_id,
                ),
            )
            if cursor.rowcount == 0:
                return jsonify({"error": "Data sensor tidak ditemukan."}), 404
            updated = get_record(connection, record_id)
    except ValueError as error:
        return jsonify({"error": str(error)}), 400
    return jsonify({"record": updated})


@app.delete("/api/records/<int:record_id>")
def api_delete_record(record_id):
    with closing(connect_db()) as connection, connection:
        cursor = connection.execute(
            "DELETE FROM sensor_records WHERE id = ?", (record_id,)
        )
        if cursor.rowcount == 0:
            return jsonify({"error": "Data sensor tidak ditemukan."}), 404
    return jsonify({"ok": True})


@app.post("/api/import")
def api_import_csv():
    uploaded = request.files.get("file")
    if uploaded is None or not uploaded.filename:
        return jsonify({"error": "Pilih file CSV untuk diimpor."}), 400
    try:
        text = uploaded.stream.read().decode("utf-8-sig")
        reader = csv.DictReader(io.StringIO(text))
        required = set(FEATURES)
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            missing = ", ".join(sorted(required - set(reader.fieldnames or [])))
            return jsonify({"error": f"Kolom sensor wajib tidak ditemukan: {missing}"}), 400
        rows = list(reader)
        if not rows:
            return jsonify({"error": "File CSV tidak berisi baris data."}), 400
        if len(rows) > 5_000:
            return jsonify({"error": "Impor dibatasi maksimal 5.000 baris."}), 400
        with closing(connect_db()) as connection, connection:
            created = [
                insert_record(connection, row, "csv")
                for row in rows
            ]
    except UnicodeDecodeError:
        return jsonify({"error": "File harus menggunakan encoding UTF-8."}), 400
    except (csv.Error, ValueError) as error:
        return jsonify({"error": f"Impor dibatalkan: {error}"}), 400
    return jsonify({"imported": len(created), "records": created}), 201


@app.get("/api/export")
def api_export_csv():
    fields = (
        "id",
        "recorded_at",
        "driver",
        "car",
        "lap",
        *FEATURES,
        "track_condition",
        "failure_probability",
        "risk_level",
        "prediction",
        "likely_component",
        "tire_recommendation",
        "pit_urgency",
        "source",
    )
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    with closing(connect_db()) as connection:
        rows = connection.execute(
            "SELECT * FROM sensor_records ORDER BY id"
        ).fetchall()
        writer.writerows(
            {
                field: (
                    "'" + row[field]
                    if isinstance(row[field], str)
                    and row[field].lstrip(" \t\r\n").startswith(("=", "+", "-", "@"))
                    else row[field]
                )
                for field in fields
            }
            for row in rows
        )
    return send_file(
        io.BytesIO(output.getvalue().encode("utf-8-sig")),
        mimetype="text/csv",
        as_attachment=True,
        download_name="f1_sensor_records.csv",
    )


@app.errorhandler(413)
def file_too_large(_error):
    return jsonify({"error": "Ukuran file CSV maksimal 2 MB."}), _error.code or 413


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
