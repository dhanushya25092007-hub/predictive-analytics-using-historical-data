"""Main Flask application for the Customer Segmentation System."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import time
import uuid
from datetime import date

import pandas as pd
from flask import Flask, Response, jsonify, render_template, request, url_for

from config import Config
from database.db import (
    get_all_customers,
    get_all_transactions,
    get_connection,
    get_latest_segmentation_run,
    init_db,
    insert_customer,
    insert_customers_bulk,
    insert_transactions_bulk,
    is_database_empty,
    recalculate_customer_purchase_metrics,
    save_segmentation_results,
)
from ml.analysis import analyze_purchase_patterns
from ml.clustering import CLUSTER_FEATURES, run_kmeans_segmentation
from ml.visualizer import build_plotly_charts, generate_static_charts
from utils.csv_handler import parse_customers_csv
from utils.report_generator import generate_html_report, generate_segmented_csv


def _seed_sample_data(db_path: str | None = None, charts_dir: str | None = None) -> None:
    """Load bundled sample customers and transactions into SQLite and segment them."""
    if os.path.exists(Config.SAMPLE_CUSTOMERS_CSV):
        cust_df = pd.read_csv(Config.SAMPLE_CUSTOMERS_CSV)
        insert_customers_bulk(cust_df, replace_existing=True, db_path=db_path)

    if os.path.exists(Config.SAMPLE_TRANSACTIONS_CSV):
        tx_df = pd.read_csv(Config.SAMPLE_TRANSACTIONS_CSV)
        insert_transactions_bulk(tx_df, replace_existing=True, db_path=db_path)
        recalculate_customer_purchase_metrics(db_path=db_path)

    customers_df = get_all_customers(db_path=db_path)
    if len(customers_df) >= 2:
        seg_result = run_kmeans_segmentation(
            customers_df, n_clusters=Config.DEFAULT_CLUSTERS, auto_k=False
        )
        summary_payload = {
            "segments": seg_result["segments"],
            "elbow": seg_result["elbow"],
            "pca_explained_variance": seg_result["pca_explained_variance"],
        }
        save_segmentation_results(
            segmented_df=seg_result["segmented_df"],
            n_clusters=seg_result["n_clusters"],
            silhouette=seg_result["silhouette_score"],
            inertia=seg_result["inertia"],
            features_used=seg_result["features_used"],
            summary=summary_payload,
            db_path=db_path,
        )
        generate_static_charts(
            seg_result["segmented_df"],
            elbow_data=seg_result["elbow"],
            output_dir=charts_dir,
        )


def create_app(
    db_path: str | None = None,
    charts_dir: str | None = None,
    seed_on_empty: bool = True,
) -> Flask:
    """Create and configure the Flask application instance."""
    app = Flask(__name__)
    app.config.from_object(Config)

    target_db = db_path or Config.DATABASE_PATH
    target_charts = charts_dir or Config.CHARTS_FOLDER

    os.makedirs(Config.UPLOAD_FOLDER, exist_ok=True)
    os.makedirs(target_charts, exist_ok=True)

    init_db(db_path=target_db)
    if seed_on_empty and is_database_empty(db_path=target_db):
        _seed_sample_data(db_path=target_db, charts_dir=target_charts)

    def _build_dashboard_payload() -> dict:
        customers_df = get_all_customers(db_path=target_db)
        transactions_df = get_all_transactions(db_path=target_db)
        latest_run = get_latest_segmentation_run(db_path=target_db)
        analysis = analyze_purchase_patterns(customers_df, transactions_df)

        elbow_data = None
        segment_cards = analysis.get("segment_summary", [])
        if latest_run and "summary" in latest_run:
            elbow_data = latest_run["summary"].get("elbow")
            stored_segments = latest_run["summary"].get("segments", [])
            if stored_segments and len(stored_segments) == len(segment_cards):
                segment_cards = stored_segments

        charts = build_plotly_charts(customers_df, analysis, elbow_data=elbow_data)
        static_paths = generate_static_charts(
            customers_df, elbow_data=elbow_data, output_dir=target_charts
        )
        cache_bust = int(time.time())
        static_urls = {}
        for key, path in static_paths.items():
            filename = os.path.basename(path)
            if target_charts == Config.CHARTS_FOLDER:
                static_urls[key] = url_for("static", filename=f"charts/{filename}") + f"?v={cache_bust}"
            else:
                static_urls[key] = f"/static/charts/{filename}?v={cache_bust}"

        # Replace NaN with None for valid JSON output
        clean_customers = customers_df.where(pd.notna(customers_df), None).to_dict(orient="records")

        return {
            "kpis": analysis["kpis"],
            "analysis": analysis,
            "segments": segment_cards,
            "latest_run": latest_run,
            "charts": charts,
            "static_charts": static_urls,
            "customers": clean_customers,
        }

    @app.route("/")
    def index() -> str:
        return render_template("index.html")

    @app.route("/api/dashboard", methods=["GET"])
    def get_dashboard():
        return jsonify(_build_dashboard_payload())

    @app.route("/api/segment", methods=["POST"])
    def perform_segmentation():
        payload = request.get_json(silent=True) or {}
        auto_k = bool(payload.get("auto_k", False))
        n_clusters = payload.get("n_clusters", Config.DEFAULT_CLUSTERS)
        features = payload.get("features") or CLUSTER_FEATURES

        customers_df = get_all_customers(db_path=target_db)
        if len(customers_df) < 2:
            return (
                jsonify({"error": "At least 2 customers are required to run K-Means clustering."}),
                400,
            )

        try:
            k_val = None if auto_k else int(n_clusters)
            seg_result = run_kmeans_segmentation(
                customers_df,
                n_clusters=k_val,
                auto_k=auto_k,
                features=features,
            )
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

        summary_payload = {
            "segments": seg_result["segments"],
            "elbow": seg_result["elbow"],
            "pca_explained_variance": seg_result["pca_explained_variance"],
        }
        save_segmentation_results(
            segmented_df=seg_result["segmented_df"],
            n_clusters=seg_result["n_clusters"],
            silhouette=seg_result["silhouette_score"],
            inertia=seg_result["inertia"],
            features_used=seg_result["features_used"],
            summary=summary_payload,
            db_path=target_db,
        )
        dashboard = _build_dashboard_payload()
        dashboard["message"] = (
            f"Segmentation complete: {seg_result['n_clusters']} customer segments identified."
        )
        return jsonify(dashboard)

    @app.route("/api/upload", methods=["POST"])
    def upload_csv():
        if "file" not in request.files:
            return jsonify({"error": "No CSV file provided."}), 400

        file = request.files["file"]
        if not file or not file.filename:
            return jsonify({"error": "Please select a CSV file to upload."}), 400

        if not file.filename.lower().endswith(".csv"):
            return jsonify({"error": "Only .csv files are supported."}), 400

        mode = request.form.get("mode", "replace").lower()
        replace_existing = mode != "append"

        try:
            parsed_df = parse_customers_csv(file.read())
            inserted = insert_customers_bulk(
                parsed_df, replace_existing=replace_existing, db_path=target_db
            )
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

        dashboard = _build_dashboard_payload()
        dashboard["message"] = (
            f"Uploaded {inserted} customer records successfully. "
            "Click 'Perform Segmentation' to group them into clusters."
        )
        return jsonify(dashboard)

    @app.route("/api/customers", methods=["POST"])
    def add_customer():
        data = request.get_json(silent=True) or {}
        try:
            name = str(data.get("name", "")).strip()
            if not name:
                raise ValueError("Customer name is required.")
            age = int(data["age"])
            income = float(data["annual_income"])
            score = float(data["spending_score"])
            freq = int(data.get("purchase_frequency", 1))
            total_spending = float(data.get("total_spending", 0.0))
            gender = str(data.get("gender", "Other")).strip() or "Other"
            category = str(data.get("preferred_category", "General")).strip() or "General"
        except (KeyError, TypeError, ValueError) as exc:
            return jsonify({"error": f"Invalid customer input: {exc}"}), 400

        if not (18 <= age <= 100):
            return jsonify({"error": "Age must be between 18 and 100."}), 400
        if not (1 <= score <= 100):
            return jsonify({"error": "Spending score must be between 1 and 100."}), 400
        if income < 0 or freq < 0 or total_spending < 0:
            return jsonify({"error": "Income, frequency, and spending must be non-negative."}), 400

        code = f"CUST-{uuid.uuid4().hex[:6].upper()}"
        aov = round(total_spending / max(freq, 1), 2)
        insert_customer(
            {
                "customer_code": code,
                "name": name,
                "gender": gender,
                "age": age,
                "annual_income": round(income, 2),
                "spending_score": round(score, 1),
                "purchase_frequency": freq,
                "total_spending": round(total_spending, 2),
                "avg_purchase_value": aov,
                "preferred_category": category,
                "last_purchase_date": date.today().isoformat(),
            },
            db_path=target_db,
        )
        dashboard = _build_dashboard_payload()
        dashboard["message"] = f"Added customer {name} ({code})."
        return jsonify(dashboard), 201

    @app.route("/api/transactions/<customer_code>", methods=["GET"])
    def get_customer_transactions(customer_code: str):
        with get_connection(target_db) as conn:
            cust = conn.execute(
                "SELECT * FROM customers WHERE customer_code = ?", (customer_code,)
            ).fetchone()
            if not cust:
                return jsonify({"error": "Customer not found."}), 404
            rows = conn.execute(
                """
                SELECT transaction_code, purchase_date, category, amount, items_count, payment_method
                FROM transactions
                WHERE customer_code = ?
                ORDER BY purchase_date DESC
                """,
                (customer_code,),
            ).fetchall()
        return jsonify(
            {
                "customer": dict(cust),
                "transactions": [dict(r) for r in rows],
            }
        )

    @app.route("/api/reset-sample", methods=["POST"])
    def reset_sample_data():
        _seed_sample_data(db_path=target_db, charts_dir=target_charts)
        dashboard = _build_dashboard_payload()
        dashboard["message"] = "Sample dataset restored and segmented (200 customers)."
        return jsonify(dashboard)

    @app.route("/api/export/csv", methods=["GET"])
    def export_csv():
        customers_df = get_all_customers(db_path=target_db)
        csv_text = generate_segmented_csv(customers_df)
        return Response(
            csv_text,
            mimetype="text/csv",
            headers={"Content-Disposition": "attachment; filename=segmented_customers.csv"},
        )

    @app.route("/api/export/report", methods=["GET"])
    def export_report():
        customers_df = get_all_customers(db_path=target_db)
        transactions_df = get_all_transactions(db_path=target_db)
        latest_run = get_latest_segmentation_run(db_path=target_db)
        analysis = analyze_purchase_patterns(customers_df, transactions_df)
        elbow_data = (
            latest_run["summary"].get("elbow")
            if latest_run and "summary" in latest_run
            else None
        )
        chart_paths = generate_static_charts(
            customers_df, elbow_data=elbow_data, output_dir=target_charts
        )
        html_content = generate_html_report(customers_df, analysis, latest_run, chart_paths)
        return Response(
            html_content,
            mimetype="text/html",
            headers={
                "Content-Disposition": "attachment; filename=customer_segmentation_report.html"
            },
        )

    @app.route("/api/export/template", methods=["GET"])
    def export_template():
        template_csv = (
            "customer_code,name,gender,age,annual_income,spending_score,"
            "purchase_frequency,total_spending,preferred_category,last_purchase_date\n"
            "CUST-2001,Aarav Mehta,Male,29,72000,78,9,1850.50,Electronics,2026-12-01\n"
            "CUST-2002,Sophia Verma,Female,42,105000,25,3,620.00,Home & Living,2026-11-20\n"
        )
        return Response(
            template_csv,
            mimetype="text/csv",
            headers={"Content-Disposition": "attachment; filename=customer_upload_template.csv"},
        )

    return app


app = create_app()

if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)
