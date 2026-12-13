# Dark Store Demand Forecaster

A Streamlit prototype inspired by the dashboard in the supplied screenshot.

## Run locally
1. Install Python 3.10 or newer.
2. Extract this ZIP.
3. Open a terminal in this folder.
4. Run:
   ```bash
   pip install -r requirements.txt
   streamlit run app.py
   ```
5. Open the local URL printed by Streamlit (usually http://localhost:8501).

## Data
The app starts with generated demo sales data so the dashboard works immediately.
To use your own data, upload a CSV with these required columns:
- `date` (date or timestamp)
- `store`
- `product`
- `units_sold`

Optional:
- `closing_stock`

Use one row per day, store and product (or multiple transaction rows that can be aggregated by day).

## Important real-time limitation
The live transaction pulse refreshes every 15 seconds but is simulated. The app is NOT connected to Blinkit or any private retail platform. For genuine live forecasts, connect an authorized POS/order/inventory API or database and replace the demo data loader with that feed. Never use private customer data without authorization.

## Model notes
The dashboard compares a previous-week baseline, Ridge Regression and HistGradientBoostingRegressor using a chronological hold-out split. Forecasts in this starter version use a recent-demand baseline with weekday adjustment; production forecasting should be validated with sufficient history, promotions, holidays, stockout corrections and replenishment lead times.
