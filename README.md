# Customer Segmentation & Purchase Pattern Analytics System

A complete, beginner-friendly Customer Segmentation web application built with **Python Flask**, **Scikit-learn (K-Means)**, **Pandas**, **NumPy**, **SQLite**, **Plotly**, **Matplotlib**, **Seaborn**, and **Bootstrap 5**.

## Key Features

1. **K-Means Customer Clustering**
   - Groups customers based on **Age**, **Annual Income**, **Spending Score**, **Purchase Frequency**, and **Total Spending**.
   - Supports manual cluster selection (`K = 3..8`) as well as **Auto-Optimal K** selection using Silhouette Score and the Elbow Method.
   - Automatically maps clusters to readable business personas (e.g., *VIP High-Value Loyalists*, *Young Trendsetters*, *Affluent Conservative Savers*, *Budget-Conscious Occasional Buyers*) with marketing recommendations.

2. **Purchase Pattern Analysis**
   - Analyzes customer purchase history (`data/sample_transactions.csv`) stored in SQLite.
   - Calculates total spending, purchase frequency, average order value, category preferences, age-group spending patterns, and monthly revenue trends.

3. **Interactive & Statistical Data Visualizations**
   - **Plotly**: Donut/Pie chart of segment distribution, Group Comparison Bar chart, 2D Cluster Scatter (with centroids), 3D Cluster Scatter, Income vs Spending by Age Group, Category Revenue Bar chart, Monthly Trend, and Elbow/Silhouette Curve.
   - **Matplotlib & Seaborn**: Feature Correlation Heatmap, Segment Behavioral Boxplots, and Elbow/Silhouette Plots.

4. **Dashboard Functionalities**
   - Upload custom customer datasets via **CSV** (supports both full schema and Mall-Customers-style columns).
   - Add individual customers manually or restore the 200-customer sample dataset anytime.
   - Search, filter by segment/category, paginate customer details, and inspect individual customer purchase history.
   - Download **Segmented Customers (CSV)**, **Full Analysis Report (HTML with embedded charts)**, and **Sample Upload Template (CSV)**.

## Project Structure

```text
├── app.py                     # Main Flask application & API endpoints
├── config.py                  # Configuration paths and clustering defaults
├── requirements.txt           # Python dependencies
├── README.md                  # Setup and usage documentation
├── data/
│   ├── sample_customers.csv   # 200 sample customer records
│   └── sample_transactions.csv# 1,618 linked sample purchase transactions
├── database/
│   ├── __init__.py
│   └── db.py                  # SQLite schema & CRUD/aggregation queries
├── ml/
│   ├── __init__.py
│   ├── clustering.py          # K-Means, StandardScaler, PCA, Elbow/Silhouette
│   ├── analysis.py            # Purchase pattern & demographic analytics
│   └── visualizer.py          # Plotly figures + Matplotlib/Seaborn PNG generators
├── utils/
│   ├── __init__.py
│   ├── csv_handler.py         # Flexible CSV parsing & validation
│   └── report_generator.py    # Downloadable CSV & HTML report builders
├── static/
│   ├── css/style.css          # Custom dashboard styling
│   ├── js/dashboard.js        # Frontend interactivity & Plotly rendering
│   └── charts/                # Generated Matplotlib/Seaborn PNG charts
├── templates/
│   └── index.html             # Responsive Bootstrap 5 dashboard UI
└── tests/
    └── test_app.py            # Automated unit & Flask integration tests
```

## Installation & Running Instructions

### 1. Create a Virtual Environment (Recommended)

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the Application

```bash
python app.py
```

Open your browser and go to:
`http://127.0.0.1:5000`

### 4. Run Automated Tests

```bash
python -m unittest discover -s tests -v
```
