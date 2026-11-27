"""Streamlit entry point for the F1 sensor dashboard."""

import csv
import io
from contextlib import closing

import streamlit as st
import streamlit.components.v1 as components

import app as dashboard


st.set_page_config(page_title="F1 Sensor Dashboard", page_icon="🏁", layout="wide")

CSV_FIELDS = (
    "id",
    "recorded_at",
    "driver",
    "car",
    "lap",
    *dashboard.FEATURES,
    "track_condition",
    "failure_probability",
    "risk_level",
    "prediction",
    "likely_component",
    "tire_recommendation",
    "pit_urgency",
    "source",
)


def load_records():
    with closing(dashboard.connect_db()) as connection:
        rows = connection.execute(
            "SELECT * FROM sensor_records ORDER BY id DESC LIMIT 200"
        ).fetchall()
        total = connection.execute(
            "SELECT COUNT(*) FROM sensor_records"
        ).fetchone()[0]
    return [dashboard.serialize_record(row) for row in rows], total


def load_summary():
    with closing(dashboard.connect_db()) as connection:
        return connection.execute(
            """SELECT COUNT(*) AS total,
                SUM(CASE WHEN risk_level = 'tinggi' THEN 1 ELSE 0 END) AS high_risk,
                SUM(CASE WHEN source = 'synthetic' THEN 1 ELSE 0 END) AS demo_rows,
                SUM(CASE WHEN pit_urgency != 'LANJUTKAN' THEN 1 ELSE 0 END) AS pit_alerts
                FROM sensor_records"""
        ).fetchone()


def create_csv_download():
    with closing(dashboard.connect_db()) as connection:
        rows = connection.execute(
            "SELECT * FROM sensor_records ORDER BY id"
        ).fetchall()
    records = [dashboard.serialize_record(row) for row in rows]
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=CSV_FIELDS)
    writer.writeheader()
    for record in records:
        writer.writerow(
            {
                field: (
                    "'" + record[field]
                    if isinstance(record[field], str)
                    and record[field].lstrip(" \t\r\n").startswith(("=", "+", "-", "@"))
                    else record[field]
                )
                for field in CSV_FIELDS
            }
        )
    return output.getvalue().encode("utf-8-sig")


def render_sensor_form(record=None, key_prefix="new", submit_label=None):
    record = record or {}
    with st.form(f"{key_prefix}_sensor_form"):
        first, second, third = st.columns(3)
        with first:
            driver = st.text_input(
                "Pembalap",
                value=record.get("driver", "Demo Driver"),
                key=f"{key_prefix}_driver",
            )
            car = st.text_input(
                "Mobil",
                value=record.get("car", "F1-01"),
                key=f"{key_prefix}_car",
            )
            lap = st.number_input(
                "Lap",
                min_value=1,
                max_value=300,
                value=int(record.get("lap", 1)),
                step=1,
                key=f"{key_prefix}_lap",
            )
        with second:
            rpm = st.number_input(
                "RPM", 0.0, 20_000.0, float(record.get("rpm", 12_000)), step=100.0,
                key=f"{key_prefix}_rpm",
            )
            engine_temp = st.number_input(
                "Suhu mesin (°C)", 0.0, 250.0,
                float(record.get("engine_temp", 100)), step=1.0,
                key=f"{key_prefix}_engine_temp",
            )
            oil_pressure = st.number_input(
                "Tekanan oli (bar)", 0.0, 15.0,
                float(record.get("oil_pressure", 3.0)), step=0.1,
                key=f"{key_prefix}_oil_pressure",
            )
        with third:
            brake_temp = st.number_input(
                "Suhu rem (°C)", 0.0, 1_500.0,
                float(record.get("brake_temp", 650)), step=10.0,
                key=f"{key_prefix}_brake_temp",
            )
            tire_wear = st.number_input(
                "Keausan ban (%)", 0.0, 100.0,
                float(record.get("tire_wear", 30)), step=1.0,
                key=f"{key_prefix}_tire_wear",
            )
            track_condition = st.selectbox(
                "Kondisi lintasan",
                ("dry", "damp", "wet"),
                index=("dry", "damp", "wet").index(
                    record.get("track_condition", "dry")
                ),
                key=f"{key_prefix}_track_condition",
            )
        submitted = st.form_submit_button(
            submit_label
            or ("Simpan perubahan" if record else "Analisis dan simpan"),
            type="primary",
        )
    payload = {
        "driver": driver,
        "car": car,
        "lap": lap,
        "rpm": rpm,
        "engine_temp": engine_temp,
        "oil_pressure": oil_pressure,
        "brake_temp": brake_temp,
        "tire_wear": tire_wear,
        "track_condition": track_condition,
    }
    return submitted, payload


def save_new_record(payload):
    with closing(dashboard.connect_db()) as connection, connection:
        return dashboard.insert_record(connection, payload, "manual")


def update_record(record_id, payload):
    record = dashboard.validate_record(payload)
    analysis = dashboard.analyze_record(record)
    with closing(dashboard.connect_db()) as connection, connection:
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
                *(record[name] for name in dashboard.FEATURES),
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
            raise ValueError("Data sensor tidak ditemukan.")


def import_csv(uploaded_file):
    contents = uploaded_file.getvalue()
    if len(contents) > 2 * 1024 * 1024:
        raise ValueError("Ukuran file CSV maksimal 2 MB.")
    try:
        text = contents.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise ValueError("File harus menggunakan encoding UTF-8.") from error

    reader = csv.DictReader(io.StringIO(text))
    required = set(dashboard.FEATURES)
    if reader.fieldnames is None or not required.issubset(reader.fieldnames):
        missing = ", ".join(sorted(required - set(reader.fieldnames or [])))
        raise ValueError(f"Kolom sensor wajib tidak ditemukan: {missing}")
    rows = list(reader)
    if not rows:
        raise ValueError("File CSV tidak berisi baris data.")
    if len(rows) > 5_000:
        raise ValueError("Impor dibatasi maksimal 5.000 baris.")

    with closing(dashboard.connect_db()) as connection, connection:
        for row in rows:
            dashboard.validate_record(row)
        return [
            dashboard.insert_record(connection, row, "csv")
            for row in rows
        ]


def render_analysis(record):
    analysis = dashboard.analyze_record(record)
    st.metric("Risiko kegagalan", f"{analysis['failure_probability']}%")
    st.write(f"**Level risiko:** {analysis['risk_level'].capitalize()}")
    st.write(f"**Prediksi:** {analysis['prediction']}")
    st.write(f"**Komponen yang perlu dipantau:** {analysis['likely_component']}")
    recommendation = analysis["recommendation"]
    st.write(
        f"**Rekomendasi pit stop:** {recommendation['urgency']} — "
        f"ban {recommendation['compound']}"
    )
    st.caption(recommendation["reason"])


def render_topology_animation():
    components.html(
        """
        <style>
            html, body { margin: 0; background: #0b0f16; }
            .topology-wrap {
                position: relative;
                height: 360px;
                overflow: hidden;
                border: 1px solid #252d3b;
                border-radius: 12px;
                background: radial-gradient(ellipse at 50% 40%, #171e2a, #0b0f16 72%);
            }
            #topology-canvas { display: block; width: 100%; height: 100%; }
            .topology-note {
                position: absolute;
                bottom: 10px;
                left: 12px;
                padding: 8px 10px;
                border: 1px solid #252d3b;
                border-radius: 8px;
                color: #bdc5d2;
                background: rgb(18 22 32 / 92%);
                font: 11px Segoe UI, Arial, sans-serif;
            }
        </style>
        <div class="topology-wrap">
            <canvas id="topology-canvas"
                aria-label="Animasi topologi server federasi dan tiga tim"></canvas>
            <div class="topology-note">
                Ilustrasi alur model. Tidak ada pelatihan federasi berjalan di belakang animasi.
            </div>
        </div>
        <script>
            const canvas = document.getElementById("topology-canvas");
            const context = canvas.getContext("2d");
            const teams = [
                { car: "RB20", color: "#5da2ff" },
                { car: "SF-24", color: "#ff5757" },
                { car: "W15", color: "#55dbcc" },
            ];

            function resizeCanvas() {
                const ratio = Math.min(window.devicePixelRatio || 1, 1.5);
                const bounds = canvas.getBoundingClientRect();
                canvas.width = bounds.width * ratio;
                canvas.height = bounds.height * ratio;
                context.setTransform(ratio, 0, 0, ratio, 0, 0);
            }

            function drawNode(x, y, color, label) {
                context.beginPath();
                context.arc(x, y, 25, 0, Math.PI * 2);
                context.fillStyle = "#10151e";
                context.strokeStyle = color;
                context.lineWidth = 2.5;
                context.fill();
                context.stroke();
                context.fillStyle = "#f4f5f7";
                context.font = "bold 9px Segoe UI, Arial";
                context.textAlign = "center";
                context.textBaseline = "middle";
                context.fillText(label, x, y);
                context.textBaseline = "alphabetic";
            }

            function drawTopology(timestamp) {
                const width = canvas.clientWidth;
                const height = canvas.clientHeight;
                context.clearRect(0, 0, width, height);
                const server = { x: width / 2, y: height * 0.37 };
                const mobile = width < 550;

                teams.forEach((team, index) => {
                    const node = {
                        x: mobile
                            ? width * (index + 1) / 4
                            : width * (0.18 + index * 0.32),
                        y: height * 0.80,
                    };
                    context.beginPath();
                    context.moveTo(server.x, server.y);
                    context.lineTo(node.x, node.y);
                    context.setLineDash([5, 6]);
                    context.strokeStyle = "#303848";
                    context.lineWidth = 1.5;
                    context.stroke();
                    context.setLineDash([]);

                    const progress = (timestamp / 2200 + index * 0.32) % 1;
                    const x = server.x + (node.x - server.x) * progress;
                    const y = server.y + (node.y - server.y) * progress;
                    context.beginPath();
                    context.arc(x, y, 4, 0, Math.PI * 2);
                    context.fillStyle = "#06b6d4";
                    context.fill();
                    drawNode(node.x, node.y, team.color, team.car);
                });

                drawNode(server.x, server.y, "#e10600", "SERVER");
                context.fillStyle = "#c9d2df";
                context.font = "12px Segoe UI, Arial";
                context.textAlign = "center";
                context.fillText("Menunggu · 0/5", server.x, 20);
                requestAnimationFrame(drawTopology);
            }

            resizeCanvas();
            window.addEventListener("resize", resizeCanvas);
            requestAnimationFrame(drawTopology);
        </script>
        """,
        height=380,
        scrolling=False,
    )


st.title("🏁 F1 Sensor Dashboard")
st.caption("Pemantauan data sensor, risiko komponen, dan rekomendasi pit stop.")
st.warning(
    "Model ini untuk edukasi dan menggunakan data sintetis; bukan model "
    "operasional atau untuk keputusan keselamatan."
)
if "notice" in st.session_state:
    st.success(st.session_state.pop("notice"))
if "last_analysis" in st.session_state:
    with st.expander("Analisis data terakhir", expanded=True):
        render_analysis(st.session_state.pop("last_analysis"))

summary = load_summary()
records, total = load_records()
demo_rows = summary["demo_rows"] or 0

overview, analyze_tab, add_data, manage_data, csv_tab = st.tabs(
    ("Ringkasan", "Analisis", "Tambah data", "Kelola data", "Impor / ekspor CSV")
)

with overview:
    metrics = st.columns(4)
    metrics[0].metric("Total data", summary["total"] or 0)
    metrics[1].metric("Risiko tinggi", summary["high_risk"] or 0)
    metrics[2].metric("Peringatan pit", summary["pit_alerts"] or 0)
    metrics[3].metric("Baris sintetis", demo_rows)

    st.subheader("Topologi server & tiga garasi tim")
    st.caption("Server membagikan model dan menerima pembaruan dari tiap node.")
    render_topology_animation()

    garages = st.columns(3)
    garage_details = (
        ("🔵 Red Bull Racing · RB20", "Node contoh · Austria"),
        ("🔴 Scuderia Ferrari · SF-24", "Node contoh · Monza"),
        ("🟢 Mercedes-AMG · W15", "Node contoh · Silverstone"),
    )
    for column, (team, track) in zip(garages, garage_details):
        with column.container(border=True):
            st.markdown(f"#### {team}")
            st.caption(track)
            st.success("Node siap")

    model = dashboard.get_failure_model()
    st.subheader("Faktor model")
    st.bar_chart(
        {
            "Kepentingan fitur": {
                name: float(score)
                for name, score in zip(
                    dashboard.FEATURES, model.feature_importances_
                )
            }
        }
    )
    st.subheader("Data sensor terbaru")
    st.dataframe(records, use_container_width=True, hide_index=True)
    if total > len(records):
        st.caption(f"Menampilkan 200 data terbaru dari {total} data.")

with analyze_tab:
    st.subheader("Analisis sensor tanpa menyimpan")
    st.caption("Periksa estimasi risiko dan rekomendasi pit sebelum menambahkan data.")
    submitted, payload = render_sensor_form(
        key_prefix="analyze",
        submit_label="Analisis sensor",
    )
    if submitted:
        try:
            record = dashboard.validate_record(payload)
        except ValueError as error:
            st.error(str(error))
        else:
            render_analysis(record)

with add_data:
    st.subheader("Tambah pembacaan sensor")
    submitted, payload = render_sensor_form()
    if submitted:
        try:
            saved = save_new_record(payload)
        except ValueError as error:
            st.error(str(error))
        else:
            st.session_state["notice"] = (
                f"Data lap {saved['lap']} berhasil disimpan."
            )
            st.session_state["last_analysis"] = saved
            st.rerun()

with manage_data:
    st.subheader("Edit atau hapus data")
    if not records:
        st.info("Belum ada data sensor.")
    else:
        selected_id = st.selectbox(
            "Pilih data",
            [record["id"] for record in records],
            format_func=lambda record_id: next(
                f"#{record_id} — {record['driver']} / {record['car']} / lap {record['lap']}"
                for record in records
                if record["id"] == record_id
            ),
        )
        selected = next(record for record in records if record["id"] == selected_id)
        submitted, payload = render_sensor_form(
            selected, key_prefix=f"edit_{selected_id}"
        )
        if submitted:
            try:
                update_record(selected_id, payload)
            except ValueError as error:
                st.error(str(error))
            else:
                st.session_state["notice"] = f"Data #{selected_id} berhasil diperbarui."
                st.rerun()

        confirm_delete = st.checkbox(
            f"Saya yakin ingin menghapus data #{selected_id}.",
            key=f"confirm_delete_{selected_id}",
        )
        if st.button(
            "Hapus data terpilih",
            disabled=not confirm_delete,
            type="secondary",
            key=f"delete_{selected_id}",
        ):
            with closing(dashboard.connect_db()) as connection, connection:
                connection.execute(
                    "DELETE FROM sensor_records WHERE id = ?", (selected_id,)
                )
            st.session_state["notice"] = f"Data #{selected_id} berhasil dihapus."
            st.rerun()

with csv_tab:
    st.subheader("Impor data CSV")
    st.caption(
        "Kolom wajib: rpm, engine_temp, oil_pressure, brake_temp, tire_wear. "
        "Kolom driver, car, lap, dan track_condition bersifat opsional."
    )
    uploaded_file = st.file_uploader("Pilih file CSV", type=("csv",))
    if uploaded_file is not None and st.button("Impor CSV", type="primary"):
        try:
            imported = import_csv(uploaded_file)
        except (csv.Error, ValueError) as error:
            st.error(f"Impor dibatalkan: {error}")
        else:
            st.session_state["notice"] = f"Berhasil mengimpor {len(imported)} baris."
            st.rerun()

    st.subheader("Ekspor data")
    st.download_button(
        "Unduh seluruh data sebagai CSV",
        data=create_csv_download(),
        file_name="f1_sensor_records.csv",
        mime="text/csv",
    )
