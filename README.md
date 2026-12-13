# Iris K-Means Clustering Model (Task D3)

Clean Architecture **K-Means Clustering AI Model & Web Dashboard** built on `IRIS.csv` to categorize Iris dataset objects into clusters.

## Project Structure

```text
Assignemt2Ai/
├── IRIS.csv           # Iris dataset (150 objects, 4 features)
├── main.py            # Composition root & entrypoint (trains model + starts dashboard)
├── domain.py          # Domain entities, abstract interfaces & application use cases
├── kmeans_model.py    # CSV repository & scikit-learn K-Means++ clustering engine
├── server.py          # HTTP REST API & static file server
├── web/               # Interactive dashboard UI
│   ├── index.html
│   ├── styles.css
│   ├── charts.js
│   └── app.js
├── requirements.txt
└── README.md
```

## Run the App

```bash
python main.py
```

Then open **http://127.0.0.1:8000** in your browser.

Keep the terminal running while using the dashboard. To use a different port:

```bash
python main.py --port 8001
```
