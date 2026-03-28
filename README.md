# 📊 Trader Behavior vs Market Sentiment Analysis

> **PrimeTrade.ai — Junior Data Scientist Assignment**
> Analyzing how Bitcoin market sentiment (Fear & Greed Index) influences trader performance on Hyperliquid.

---

## 🎯 Problem Statement

Can market sentiment (Fear vs. Greed) predict trader performance? This project analyzes 211,224 trades from 32 Hyperliquid traders across 2024 to uncover behavioral patterns and generate actionable trading insights.

---

## 📁 Project Structure

```
trader_analysis/
├── data/
│   ├── fear_greed_index.csv         # Bitcoin Fear & Greed Index (daily)
│   └── historical_data.csv          # Hyperliquid trade history
│
├── notebooks/
│   └── trader_analysis.ipynb        # ← Main analysis notebook (run this)
│
├── outputs/                         # Generated charts (auto-created)
│   ├── 01_pnl_distribution.png
│   ├── 02_sentiment_vs_performance.png
│   ├── 03_trade_frequency_sentiment.png
│   ├── 04_size_vs_pnl.png
│   ├── 05_top_vs_worst_traders.png
│   ├── 06_winrate_vs_netpnl.png
│   ├── 07_sentiment_timeline.png
│   ├── 08_trader_clustering.png
│   ├── 09_monthly_sentiment_heatmap.png
│   └── 10_long_vs_short_sentiment.png
│
├── src/
│   └── analysis.py                  # Standalone Python script version
│
├── requirements.txt
└── README.md
```

---

## 📦 Installation

```bash
# 1. Clone the repo
git clone https://github.com/yourusername/trader-sentiment-analysis.git
cd trader-sentiment-analysis

# 2. Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Add your datasets to data/ folder
# - fear_greed_index.csv
# - historical_data.csv
```

---

## 🚀 How to Run

### Option A: Jupyter Notebook (recommended)
```bash
jupyter notebook notebooks/trader_analysis.ipynb
```

### Option B: Python Script
```bash
python src/analysis.py
```

Charts will be saved to `outputs/`.

---

## 📊 Dataset Description

### 1. Fear & Greed Index (`fear_greed_index.csv`)
| Column | Description |
|--------|-------------|
| `date` | Date (YYYY-MM-DD) |
| `fg_value` | Index value 0–100 |
| `sentiment` | Extreme Fear / Fear / Neutral / Greed / Extreme Greed |

### 2. Historical Trader Data (`historical_data.csv`)
| Column | Description |
|--------|-------------|
| `Account` | Trader wallet address |
| `Coin` | Trading pair (BTC, ETH, SOL…) |
| `Execution Price` | Price at execution |
| `Size USD` | Trade size in USD |
| `Side` | BUY / SELL |
| `Direction` | Open Long / Close Long / Open Short / Close Short / etc. |
| `Closed PnL` | Realized profit/loss at close |
| `Fee` | Trading fee charged |
| `Timestamp IST` | Trade time (IST, DD-MM-YYYY HH:MM) |

---

## 🔑 Key Findings

| Finding | Detail |
|---------|--------|
| 🏆 Best performer | $1.6M net PnL · 79.3% win rate |
| 😱 Fear beats Greed | $118 avg PnL in Fear vs $59 in Greed |
| 📈 High win cohort | 91% of traders are net profitable |
| 🔄 Fear drives volume | 37% more trades during Fear periods |
| ⚖️ Size isn't everything | Medium trades outperform XL on avg PnL |

---

## 💼 Business Recommendations

1. **Fear-Signal Alert Product** — Notify traders when F&G < 25
2. **Sentiment-Aware Risk Engine** — Dynamic position limits
3. **Trader Tier Program** — Cluster-based fee structures
4. **Copy-Trading Feature** — Surface top trader strategies
5. **Position Size Guard-Rails** — Warn on XL quintile entries
6. **Seasonal Strategy Guides** — May–June Greed yields peak PnL

---

## 🛠 Tech Stack

- Python 3.11
- Pandas, NumPy
- Matplotlib, Seaborn
- Scikit-learn (KMeans, PCA)
- Jupyter Notebook

---

## 👤 Author

Data Science Assignment · PrimeTrade.ai · 2025
