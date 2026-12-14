# LOB mid-price forecasting

Baselines for 3-class mid-price movement prediction on FI-2010.

    pip install -r requirements.txt
    python scripts/download_data.py
    python -m scripts.run_baselines --horizon 10

Layout: `lob/data.py` (loading, splits), `lob/features.py`, `lob/models.py`,
`lob/evaluation.py`, `lob/experiment.py`.

Notes
- Labels are the precomputed FI-2010 ones (+1 up, 0 stationary, -1 down), so no tau is chosen here.
- Features are ordered ask first: (P_ask, V_ask, P_bid, V_bid) per level.
- Stock boundaries are inferred from price jumps larger than 3%.
- Data is split by time; the test days are never used for fitting.

