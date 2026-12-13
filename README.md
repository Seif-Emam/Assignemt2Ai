# Student Performance Analytics & K-Means Clustering (100% Real Data)

Clean Architecture AI Analytics & Unsupervised K-Means++ Clustering application built directly on all **1,000,000 real student records** in `student_performance.csv` — zero synthetic or fake data.

## Project Structure

```text
Assignemt2Ai/
├── student_performance.csv   # Real 1,000,000-row dataset (6 columns)
├── main.py                   # Composition root & CLI entrypoint
├── domain.py                 # Pure domain entities, ports & use cases
├── student_analytics.py      # 1M-row EDA, scaling, PCA & K-Means++ engine
├── server.py                 # Multi-threaded HTTP REST API & static host
├── web/                      # Interactive dashboard frontend
│   ├── index.html
│   ├── styles.css
│   ├── charts.js
│   └── app.js
├── requirements.txt
├── README.md
└── PROJECT_DOCUMENTATION.md  # Full architecture, findings & technical guide
```

## Quick Start

```powershell
pip install -r requirements.txt
python main.py
```

Then open **http://127.0.0.1:8000** in your browser.
