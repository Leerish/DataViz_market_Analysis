# 📊 Financial Market Structure Analysis

### Using Correlation Network Visualization

---

## 🚀 Overview

This project analyzes the **structural relationships between financial assets** using correlation-based techniques and network visualization.

Financial markets are complex systems where asset relationships evolve over time. This project aims to uncover these relationships using:

* Correlation Analysis
* Rolling Correlation
* Principal Component Analysis (PCA)
* Network Graph Visualization

The goal is to provide insights into **market connectivity, clustering, and diversification behavior**.

---

## 🎯 Objectives

* Analyze relationships between stocks using correlation
* Identify clusters of similar assets (sector-based behavior)
* Study how correlations change over time
* Visualize market structure using network graphs
* Reveal hidden patterns using PCA

---

## 📂 Dataset

* Source: Historical stock data from **S&P 500 companies**
* Data includes:

  * Adjusted closing prices
  * Time-series observations
* Multi-sector sample:

  * Technology
  * Finance
  * Healthcare
  * Energy
  * Consumer
  * Industrials

---

## 🧠 Methodology

### 1. Data Collection

Stock data is downloaded using `yfinance`.

### 2. Data Preprocessing

* Missing values handled using forward fill
* Data aligned across all selected stocks

### 3. Log Returns

Daily log returns are computed:

[
r_t = \log\left(\frac{P_t}{P_{t-1}}\right)
]

### 4. Correlation Analysis

* Pearson correlation matrix computed on returns
* Visualized using heatmaps

### 5. Rolling Correlation

* Time-varying relationships analyzed using rolling windows

### 6. Principal Component Analysis (PCA)

* Dimensionality reduction
* Identifies latent factors driving stock behavior

### 7. Correlation Network Graph

* Stocks represented as nodes
* Edges created when correlation exceeds a threshold
* Edge weight = correlation strength

### 8. Network Metrics

* Degree Centrality
* Betweenness Centrality
  Used to identify influential stocks

---

## 🖥️ GUI (Streamlit App)

An interactive dashboard is built using **Streamlit**.

### Features:

* Select stocks dynamically
* Choose date range
* Adjust correlation threshold
* View:

  * Price time series
  * Return distributions
  * Correlation heatmap
  * Rolling correlation
  * PCA visualization
  * Correlation network graph
  * Network metrics
  * Top correlated pairs

---

## 📸 Sample Outputs

* 📈 Stock Price Time Series
* 📊 Return Distribution
* 🔥 Correlation Heatmap
* 📉 Rolling Correlation
* 🧠 PCA Visualization
* 🌐 Correlation Network Graph

---

## 🛠️ Tech Stack

* **Python**
* **Pandas / NumPy** – Data processing
* **Matplotlib / Seaborn** – Visualization
* **Scikit-learn** – PCA
* **NetworkX** – Graph analysis
* **Streamlit** – GUI
* **yfinance** – Data collection

---

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/your-username/financial-market-structure.git
cd financial-market-structure
```

### 2. Create environment (Conda recommended)

```bash
conda create -n market_net python=3.11 -y
conda activate market_net
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Running the App

```bash
streamlit run app.py
```

---

## 📊 Key Insights

* Stocks tend to cluster based on **sectoral similarity**
* Correlations are **dynamic and time-dependent**
* High correlation during market stress reduces diversification benefits
* PCA reveals **latent market factors**
* Network graphs highlight **influential and interconnected assets**

---

## 📌 Conclusion

This project demonstrates that financial markets exhibit strong structural dependencies that can be effectively analyzed using correlation-based methods and network visualization.

These techniques provide deeper insights into:

* Market behavior
* Systemic risk
* Portfolio diversification
