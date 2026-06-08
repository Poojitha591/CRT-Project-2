# Market & Customer Segmentation Analysis

This project uses the Mall Customers dataset to build a customer segmentation pipeline with Python, Pandas, Matplotlib, and Scikit-Learn.

## Project goal
- Group customers by purchasing habits and demographics.
- Add customer names and format annual incomes as Indian Rupees.
- Learn an RFM-style proxy setup, PCA dimensionality reduction, and cluster profiling.

## Project structure

```
DA. Project .1/
├── data/
│   └── mall_customers_india.csv
├── src/
│   ├── __init__.py
│   └── data_preprocessing.py
├── clustering.py
├── cluster_profiling.py
├── visualization.py
├── pipeline.py
├── README.md
└── requirements.txt
```

## File responsibilities
- `data/mall_customers_india.csv`: source dataset with customer IDs, names, age, income, and spending score.
- `src/data_preprocessing.py`: loads data, preserves customer names, formats income in INR, and creates simple RFM proxies.
- `clustering.py`: computes PCA and runs KMeans clustering.
- `cluster_profiling.py`: summarizes segment profiles and lists top customers per cluster.
- `visualization.py`: plots clusters and feature distributions.
- `pipeline.py`: orchestrates the full analysis.

## Steps to run

1. Create or activate a Python environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the segmentation pipeline:

```bash
python pipeline.py
```

## What this teaches
- `RFM` concepts via proxy features: Recency, Frequency, Monetary.
- `PCA` for dimensionality reduction before visualization.
- `KMeans` for customer segment discovery.
- `cluster profiling` to summarize segment behavior.
- `INR` formatting for customer income display.
