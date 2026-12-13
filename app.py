
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(page_title="Dark Store Demand Forecaster", page_icon="📦", layout="wide")

st.markdown("""
<style>
.stApp {background: #0b1020; color: #e8edf7;}
[data-testid="stHeader"] {background: rgba(0,0,0,0);}
.block-container {padding-top: 1.2rem; max-width: 1450px;}
div[data-testid="stMetric"] {background:#151d31; border:1px solid #27334d; padding:14px; border-radius:12px;}
div[data-testid="stMetric"] label {color:#9fb0cc;}
h1,h2,h3 {color:#f4f7ff;}
.small-note {color:#9fb0cc; font-size:0.88rem;}
</style>
""", unsafe_allow_html=True)

st.title("📦 Dark Store Demand Forecaster")
st.caption("Live-refreshing demonstration • Demand prediction • Inventory replenishment • Model evaluation")

PRODUCTS = ["Milk", "Bread", "Eggs", "Rice", "Bananas", "Cooking Oil", "Curd", "Biscuits"]
STORES = ["Store A", "Store B", "Store C", "Store D"]

@st.cache_data
def make_demo_data(days=140, seed=42):
    rng = np.random.default_rng(seed)
    rows = []
    end = pd.Timestamp.now().normalize() - pd.Timedelta(days=1)
    for store_i, store in enumerate(STORES):
        for p_i, product in enumerate(PRODUCTS):
            base = 55 + p_i*14 + store_i*7
            for d in pd.date_range(end=end, periods=days, freq="D"):
                dow = d.dayofweek
                weekend = 1.18 if dow >= 5 else 1.0
                trend = 1 + (days - (end-d).days) * 0.0007
                promo = rng.choice([1.0, 1.0, 1.0, 1.25])
                noise = rng.normal(1, 0.13)
                units = max(0, int(base * weekend * trend * promo * noise))
                stock = max(0, int(units * rng.uniform(0.75, 1.5)))
                rows.append([d, store, product, units, stock])
    return pd.DataFrame(rows, columns=["date","store","product","units_sold","closing_stock"])

def clean_upload(df):
    df = df.copy()
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    required = {"date","store","product","units_sold"}
    if not required.issubset(df.columns):
        return None, "CSV must contain: date, store, product, units_sold. Optional: closing_stock."
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["units_sold"] = pd.to_numeric(df["units_sold"], errors="coerce")
    df = df.dropna(subset=["date","store","product","units_sold"])
    if "closing_stock" not in df:
        df["closing_stock"] = np.nan
    else:
        df["closing_stock"] = pd.to_numeric(df["closing_stock"], errors="coerce")
    return df, None

def features(df):
    x = df.copy().sort_values("date")
    x["dow"] = x["date"].dt.dayofweek
    x["month"] = x["date"].dt.month
    x["day"] = x["date"].dt.day
    x["weekend"] = (x["dow"] >= 5).astype(int)
    x["lag_1"] = x["units_sold"].shift(1)
    x["lag_7"] = x["units_sold"].shift(7)
    x["rolling_7"] = x["units_sold"].shift(1).rolling(7, min_periods=3).mean()
    x["rolling_28"] = x["units_sold"].shift(1).rolling(28, min_periods=7).mean()
    return x.dropna(subset=["lag_1","lag_7","rolling_7","rolling_28"])

def model_comparison(series):
    s = series.sort_values("date").copy()
    f = features(s)
    if len(f) < 20:
        return None, "Not enough history for model evaluation. Provide at least 35 daily records per store/product."
    cols = ["dow","month","day","weekend","lag_1","lag_7","rolling_7","rolling_28"]
    split = max(int(len(f)*0.8), 1)
    train, test = f.iloc[:split], f.iloc[split:]
    if len(test) < 2:
        return None, "Not enough held-out records to evaluate models."
    models = {
        "Previous-week baseline": None,
        "Ridge Regression": Ridge(alpha=1.0),
        "Gradient Boosting": HistGradientBoostingRegressor(max_iter=120, learning_rate=0.07, max_leaf_nodes=15, random_state=7)
    }
    result = []
    for name, model in models.items():
        if model is None:
            pred = test["lag_7"].to_numpy()
        else:
            model.fit(train[cols], train["units_sold"])
            pred = model.predict(test[cols])
        actual = test["units_sold"].to_numpy()
        mae = mean_absolute_error(actual, pred)
        rmse = mean_squared_error(actual, pred) ** 0.5
        mape = np.mean(np.abs((actual-pred) / np.maximum(actual,1))) * 100
        r2 = r2_score(actual, pred) if len(actual) > 1 else np.nan
        result.append([name, r2, mae, rmse, mape])
    return pd.DataFrame(result, columns=["Model","R² Score","MAE (units)","RMSE (units)","MAPE (%)"]), None

if "live_tick" not in st.session_state:
    st.session_state.live_tick = 0
if "live_units" not in st.session_state:
    st.session_state.live_units = 0

with st.sidebar:
    st.header("⚙️ Controls")
    uploaded = st.file_uploader("Upload sales CSV (optional)", type=["csv"])
    st.markdown("---")
    selected_store = st.selectbox("Store", STORES)
    selected_product = st.selectbox("Product", PRODUCTS)
    horizon = st.slider("Forecast horizon (days)", 1, 14, 7)
    safety_stock = st.slider("Safety stock (%)", 0, 50, 15)
    st.markdown("---")
    st.caption("Demo mode uses generated sample sales. Upload your own CSV to use your data.")

if uploaded:
    raw, err = clean_upload(pd.read_csv(uploaded))
    if err:
        st.error(err)
        raw = make_demo_data()
    else:
        st.success("Uploaded sales data loaded.")
else:
    raw = make_demo_data()

if raw.empty:
    st.error("No usable sales rows found.")
    st.stop()

stores = sorted(raw["store"].astype(str).unique())
products = sorted(raw["product"].astype(str).unique())
if selected_store not in stores: selected_store = stores[0]
if selected_product not in products: selected_product = products[0]

series = raw[(raw["store"].astype(str) == selected_store) & (raw["product"].astype(str) == selected_product)].copy()
series = series.groupby("date", as_index=False).agg(units_sold=("units_sold","sum"), closing_stock=("closing_stock","sum"))
series = series.sort_values("date")

tab1, tab2 = st.tabs(["1. Demand Forecaster", "2. Model Accuracy & Charts"])

with tab1:
    st.subheader("Store demand overview")
    last_date = series.date.max()
    recent = series[series.date >= last_date - pd.Timedelta(days=6)]
    avg_daily = float(recent.units_sold.mean()) if len(recent) else float(series.units_sold.mean())
    last_stock = series.closing_stock.dropna()
    stock_now = float(last_stock.iloc[-1]) if len(last_stock) and pd.notna(last_stock.iloc[-1]) else max(0, avg_daily*1.15)
    predicted = max(0, avg_daily * (1.05 if datetime.now().weekday() >= 4 else 1.0))
    recommended = max(0, int(np.ceil(predicted * (1+safety_stock/100) - stock_now)))
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("7-day average demand", f"{avg_daily:,.0f} units")
    c2.metric("Estimated available stock", f"{stock_now:,.0f} units")
    c3.metric("Next-day demand estimate", f"{predicted:,.0f} units")
    c4.metric("Suggested replenishment", f"{recommended:,.0f} units", delta="Order suggestion")

    left,right = st.columns([1.35,1])
    with left:
        st.markdown("#### Historical weekly demand")
        daily = series.set_index("date")["units_sold"].resample("D").sum().fillna(0)
        weekly = daily.resample("W").sum().reset_index(name="units_sold")
        fig = px.line(weekly, x="date", y="units_sold", markers=True, template="plotly_dark")
        fig.update_layout(height=330, margin=dict(l=10,r=10,t=20,b=10), xaxis_title="", yaxis_title="Units sold")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.markdown("#### Replenishment decision")
        if recommended > 0:
            st.warning(f"Suggested order: **{recommended:,} units** of {selected_product} for {selected_store}.")
        else:
            st.success("Current estimated stock is sufficient for the next-day forecast.")
        st.caption("Recommendation = forecast demand + safety stock − estimated available stock.")
        st.markdown("#### Forecast horizon")
        forecast_dates = pd.date_range(pd.Timestamp.now().normalize()+pd.Timedelta(days=1), periods=horizon, freq="D")
        hist_mean = series.tail(7).units_sold.mean()
        fc = []
        for dt in forecast_dates:
            dow_factor = 1.15 if dt.dayofweek >= 5 else 1.0
            fc.append(max(0, hist_mean*dow_factor))
        forecast_df = pd.DataFrame({"date":forecast_dates, "predicted_demand":np.round(fc).astype(int)})
        st.dataframe(forecast_df, hide_index=True, use_container_width=True)

    st.markdown("#### Live transaction pulse")
    @st.fragment(run_every=15)
    def live_pulse():
        st.session_state.live_tick += 1
        rng = np.random.default_rng(int(datetime.now().timestamp())//15)
        new_units = int(rng.integers(1, 8))
        st.session_state.live_units += new_units
        a,b,c = st.columns(3)
        a.metric("Demo orders since opening", st.session_state.live_tick)
        b.metric("Demo units in live pulse", st.session_state.live_units)
        c.metric("Last update", datetime.now().strftime("%H:%M:%S"))
        st.caption("This pulse is simulated to demonstrate live dashboard refresh; it is not connected to Blinkit's private order system.")
    live_pulse()

with tab2:
    st.subheader("Model accuracy comparison")
    metrics, error = model_comparison(series)
    if error:
        st.info(error)
    else:
        show = metrics.copy()
        for col in ["R² Score","MAE (units)","RMSE (units)","MAPE (%)"]:
            show[col] = show[col].map(lambda x: f"{x:.3f}" if pd.notna(x) else "—")
        st.dataframe(show, hide_index=True, use_container_width=True)
        col1,col2 = st.columns(2)
        with col1:
            st.markdown("#### Model error comparison")
            melt = metrics.melt(id_vars="Model", value_vars=["MAE (units)","RMSE (units)"], var_name="Metric", value_name="Error")
            fig = px.bar(melt, x="Model", y="Error", color="Metric", barmode="group", template="plotly_dark")
            fig.update_layout(height=350, margin=dict(l=10,r=10,t=20,b=10), xaxis_title="")
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            st.markdown("#### Actual vs predicted (hold-out sample)")
            f = features(series)
            cols = ["dow","month","day","weekend","lag_1","lag_7","rolling_7","rolling_28"]
            split = max(int(len(f)*0.8), 1)
            train, test = f.iloc[:split], f.iloc[split:]
            if len(test) > 1:
                model = HistGradientBoostingRegressor(max_iter=120, learning_rate=0.07, max_leaf_nodes=15, random_state=7)
                model.fit(train[cols], train["units_sold"])
                pred = model.predict(test[cols])
                plot = pd.DataFrame({"Actual":test.units_sold.to_numpy(),"Predicted":pred})
                fig = px.scatter(plot, x="Actual", y="Predicted", template="plotly_dark", opacity=0.8)
                lim = max(plot.max().max(), 1)
                fig.add_trace(go.Scatter(x=[0,lim], y=[0,lim], mode="lines", name="Ideal prediction", line=dict(dash="dash")))
                fig.update_layout(height=350, margin=dict(l=10,r=10,t=20,b=10))
                st.plotly_chart(fig, use_container_width=True)
    st.markdown("---")
    st.caption("Metrics are calculated from the selected store/product's historical series using a chronological 80/20 train-test split. Results depend on the uploaded data.")

st.markdown("---")
st.markdown('<p class="small-note">Prototype dashboard • Upload real POS/inventory data to replace demo data. Real-time operational use requires an authorized live data feed/API and validated inventory updates.</p>', unsafe_allow_html=True)
