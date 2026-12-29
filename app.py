"""
Pakistan E-Commerce Analytics Dashboard  (Streamlit - single file, HTML + CSS inside)
-------------------------------------------------------------------------------
Pages:
  1. Business Overview      KPIs, total sales, orders, customers
  2. Sales & Customers      trends, categories, payment methods, customer behaviour
  3. Cancellation Risk      enter order details -> cancellation risk
  4. Data Story             what the orders tell us, on one page

Run:   streamlit run app.py
"""

import base64
import io
import os
import warnings
from datetime import date
from html import escape

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

warnings.filterwarnings("ignore")

st.set_page_config(page_title="E-Commerce Analytics", layout="wide", initial_sidebar_state="collapsed")

# ----------------------------------------------------------------------
# Files
# ----------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def find_file(*names):
    """Return the first existing file from the candidates (next to app.py)."""
    for name in names:
        path = os.path.join(BASE_DIR, name)
        if os.path.exists(path):
            return path
    return None


DATA_FILE = find_file("Pakistan_Ecommerce_Cleaned.csv", "Pakistan_Ecommerce_Cleaned_1.csv")
MODEL_FILE = find_file("order_cancellation_model.pkl", "order_cancellation_model_1.pkl")
BACKGROUND_FILE = find_file("background.png")  # optional: without it the page uses a plain colour

# ----------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------
USE_COLS = [
    "increment_id", "status", "created_at", "price", "qty_ordered",
    "grand_total", "category_name_1", "payment_method", "customer_id",
    "discount_amount",
]

# Palette: #008080  #70A495  #B4C9A9  #F5EDBC  #EDBC8A  #DD8A59  #CB572C
SCALE = ["#008080", "#70A495", "#B4C9A9", "#F5EDBC", "#EDBC8A", "#DD8A59", "#CB572C"]
PALETTES = {
    "light": dict(
        bg="#FBF7E4", surface="#FBF7EF", surface2="#F4F1DF", text="#0B3333", muted="#4A6B66",
        border="#E6E2C8", grid="rgba(11,51,51,0.09)", c1="#008080", c2="#CB572C", low="#D9CC83",
        panel="rgba(251,247,228,0.86)", halo="#FBF7E4",
        glass="rgba(252,248,240,0.62)", edge="rgba(0,128,128,0.22)", veil="rgba(251,247,228,0)",
    ),
    "dark": dict(
        bg="#072929", surface="#0E3838", surface2="#164747", text="#F8F3D6", muted="#B4C9A9",
        border="#1D5151", grid="rgba(180,201,169,0.14)", c1="#70A495", c2="#DD8A59", low="#F5EDBC",
        panel="rgba(7,41,41,0.50)", halo="transparent",
        glass="rgba(12,50,50,0.62)", edge="rgba(180,201,169,0.20)", veil="rgba(7,41,41,0.88)",
    ),
}


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def money(value):
    """Format a number as Pakistani Rupees, e.g. 'Rs 12.40M'."""
    value = float(value or 0)
    if abs(value) >= 1e9:
        return f"Rs {value / 1e9:.2f}B"
    if abs(value) >= 1e6:
        return f"Rs {value / 1e6:.2f}M"
    if abs(value) >= 1e3:
        return f"Rs {value / 1e3:.1f}K"
    return f"Rs {value:,.0f}"


def rgba(hex_color, alpha):
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


# ----------------------------------------------------------------------
# Data preparation (cached, runs once)
# ----------------------------------------------------------------------
def load_raw_and_orders():
    raw = pd.read_csv(DATA_FILE, usecols=USE_COLS, low_memory=False)
    raw["created_at"] = pd.to_datetime(raw["created_at"], errors="coerce")
    for col in ["grand_total", "price", "qty_ordered", "discount_amount"]:
        raw[col] = pd.to_numeric(raw[col], errors="coerce")
    raw["item_revenue"] = raw["price"] * raw["qty_ordered"]

    orders = (
        raw.groupby("increment_id")
        .agg(
            status=("status", "first"),
            grand_total=("grand_total", "first"),
            customer_id=("customer_id", "first"),
            payment_method=("payment_method", "first"),
            created_at=("created_at", "first"),
        )
        .reset_index()
    )
    return raw, orders


def build_overview(raw, orders):
    done = orders[orders["status"] == "complete"]
    canc = orders[orders["status"] == "canceled"]
    completed, cancelled = len(done), len(canc)
    total_sales = float(done["grand_total"].sum())

    monthly = (
        done.assign(month=done["created_at"].dt.to_period("M"))
        .groupby("month")
        .agg(sales=("grand_total", "sum"), orders=("grand_total", "size"))
        .dropna()
    )
    kpis = [
        ("Total Sales", money(total_sales), "From completed orders"),
        ("Total Orders", f"{len(orders):,}", "Unique orders placed"),
        ("Completed Orders", f"{completed:,}", "Status: complete"),
        ("Customers", f"{raw['customer_id'].nunique():,}", "Unique customers"),
        ("Avg. Order Value", money(total_sales / completed if completed else 0), "Completed orders"),
        ("Cancellation Rate", f"{cancelled / (completed + cancelled) * 100:.1f}%",
         f"{cancelled:,} canceled orders"),
    ]
    return {
        "kpis": kpis,
        "period": f'{orders["created_at"].min():%b %Y} to {orders["created_at"].max():%b %Y}',
        "labels": monthly.index.astype(str).tolist(),
        "sales": monthly["sales"].round(0).tolist(),
        "orders": monthly["orders"].astype(int).tolist(),
    }


def build_insights(raw, orders):
    cat = (
        raw[raw["status"] == "complete"]
        .groupby("category_name_1")["item_revenue"].sum()
        .sort_values(ascending=False).head(10)
    )

    decided = orders[
        orders["status"].isin(["complete", "canceled"]) & orders["payment_method"].notna()
    ].copy()
    decided["is_canceled"] = (decided["status"] == "canceled").astype(int)

    pay = (
        decided.groupby("payment_method")
        .agg(orders=("is_canceled", "size"), cancel_rate=("is_canceled", "mean"))
        .query("orders >= 100")
        .sort_values("orders", ascending=False)
    )
    pay["cancel_rate"] = (pay["cancel_rate"] * 100).round(1)

    cust_counts = orders.dropna(subset=["customer_id"]).groupby("customer_id").size()
    labels = ["1", "2", "3", "4-5", "6-10", "10+"]
    buckets = (
        pd.cut(cust_counts, bins=[0, 1, 2, 3, 5, 10, np.inf], labels=labels)
        .astype(str).value_counts().reindex(labels, fill_value=0)
    )

    trend = (
        decided.assign(month=decided["created_at"].dt.to_period("M"))
        .groupby("month")["is_canceled"].mean().dropna() * 100
    )
    return {
        "cat_labels": cat.index.astype(str).tolist(),
        "cat_values": cat.round(0).tolist(),
        "pay": pay.reset_index(),
        "cust_labels": labels,
        "cust_values": buckets.tolist(),
        "repeat_rate": round((cust_counts > 1).mean() * 100, 1),
        "avg_orders": round(cust_counts.mean(), 2),
        "trend_labels": trend.index.astype(str).tolist(),
        "trend_values": trend.round(1).tolist(),
    }


def build_story(raw, orders):
    """Every number and chart series used on the Data Story page."""
    month = orders["created_at"].dt.to_period("M")
    is_done, is_canc = orders["status"] == "complete", orders["status"] == "canceled"
    done = orders[is_done]
    placed = orders.groupby(month).size()
    total = float(done["grand_total"].sum())

    def monthly_value(mask):
        return orders[mask].groupby(month[mask])["grand_total"].sum().reindex(placed.index, fill_value=0)

    sold, lost = monthly_value(is_done), monthly_value(is_canc)
    nov16, nov17 = float(sold[pd.Period("2016-11")]), float(sold[pd.Period("2017-11")])
    daily = done.groupby(done["created_at"].dt.normalize())["grand_total"].sum()

    items = raw[raw["status"] == "complete"].groupby("category_name_1")["item_revenue"].agg(["sum", "size"])
    share = (items / items.sum() * 100).drop(index="\\N", errors="ignore").sort_values("sum", ascending=False).head(7)

    decided = orders[is_done | is_canc]
    pay = (
        decided.assign(c=decided["status"] == "canceled").groupby("payment_method")["c"].agg(["size", "mean"])
        .sort_values("size", ascending=False).head(8).sort_values("mean").reset_index()
    )
    pay["cancel_rate"] = pay["mean"] * 100
    other = decided[decided["payment_method"] != "cod"]

    spend = done.groupby("customer_id")["grand_total"].sum().sort_values(ascending=False)
    running = np.insert(spend.cumsum().to_numpy() / spend.sum() * 100, 0, 0.0)
    recent = month >= placed.index[-3]

    # Why November: discounts, first-time buyers and phones
    raw_month = raw["created_at"].dt.to_period("M")
    discounted = raw["discount_amount"] > 0
    in_nov17, in_nov = raw_month == pd.Period("2017-11"), raw_month.isin([pd.Period("2016-11"), pd.Period("2017-11")])
    first_month = orders.groupby("customer_id")["created_at"].min().dt.to_period("M")
    new_buyers = first_month.value_counts().reindex(placed.index, fill_value=0)
    nov_buyers = orders.loc[month == pd.Period("2017-11"), "customer_id"].nunique()
    nov_new = first_month[first_month == pd.Period("2017-11")].index
    came_back = orders.loc[orders["customer_id"].isin(nov_new) & (month > pd.Period("2017-11")), "customer_id"].nunique()
    done_items = raw["status"] == "complete"

    def phone_share(period):
        part = raw[done_items & (raw_month == pd.Period(period))]
        phones = part.loc[part["category_name_1"] == "Mobiles & Tablets", "item_revenue"].sum()
        return float(phones / part["item_revenue"].sum() * 100)

    # Canceled orders: size, repeats, and shoppers who bought anyway on the same day
    canceled = orders[is_canc].assign(day=orders["created_at"].dt.normalize())
    bands = pd.cut(canceled["grand_total"], [-1, 1000, 5000, 25000, np.inf], labels=False)
    band_value = canceled.groupby(bands)["grand_total"].sum()
    repeat = canceled.duplicated(["customer_id", "day", "grand_total"])
    bought = set(zip(done["customer_id"], done["created_at"].dt.normalize()))
    bought_same_day = np.array([key in bought for key in zip(canceled["customer_id"], canceled["day"])])
    really_lost = float(canceled.loc[~repeat & ~bought_same_day, "grand_total"].sum())
    big = decided[decided["grand_total"] > 25000]
    return {
        "months": placed.index.astype(str).tolist(), "placed": placed.tolist(),
        "month_sold": sold.tolist(), "month_lost": lost.tolist(),
        "nov_share": (nov16 + nov17) / total * 100, "nov_growth": nov17 / nov16,
        "nov_daily": {
            y: daily.reindex(pd.date_range(f"{y}-11-01", f"{y}-11-30"), fill_value=0).tolist() for y in (2016, 2017)
        },
        "best_day": daily.idxmax(), "best_day_sales": float(daily.max()),
        "cat_names": share.index.tolist(), "cat_items": share["size"].tolist(), "cat_sales": share["sum"].tolist(),
        "sold": total, "lost": float(lost.sum()),
        "pay": pay, "other_cancel": float((other["status"] == "canceled").mean() * 100),
        "buyer_curve": [float(running[round(i / 100 * len(spend))]) for i in range(101)],
        "new_buyers": new_buyers.tolist(),
        "new_share": len(nov_new) / nov_buyers * 100, "came_back": came_back / len(nov_new) * 100,
        "disc_nov": float(discounted[in_nov17].mean() * 100), "disc_other": float(discounted[~in_nov].mean() * 100),
        "phones16": phone_share("2016-11"), "phones17": phone_share("2017-11"),
        "band_share": (band_value / band_value.sum() * 100).tolist(),
        "big_orders": float((bands == 3).mean() * 100),
        "big_cod_cancel": float((big.loc[big["payment_method"] == "cod", "status"] == "canceled").mean() * 100),
        "repeat_share": float(repeat.mean() * 100), "bought_share": float(bought_same_day.mean() * 100),
        "really_lost": really_lost,
        "worst_pay": str(pay["payment_method"].iloc[-1]), "worst_rate": float(pay["cancel_rate"].iloc[-1]),
        "last_done": int((recent & is_done).sum()),
        "last_received": int((recent & (orders["status"] == "received")).sum()),
    }


@st.cache_data(show_spinner="Loading data (first run only)...")
def load_everything(data_path, app_version):
    # app_version changes whenever app.py is saved, so old cached results are never reused
    raw, orders = load_raw_and_orders()
    payments = sorted(orders["payment_method"].dropna().unique().tolist())
    return build_overview(raw, orders), build_insights(raw, orders), payments, build_story(raw, orders)


@st.cache_resource(show_spinner="Loading cancellation model...")
def load_cancel_model(model_path):
    return joblib.load(model_path)


# ----------------------------------------------------------------------
# CSS (--bg, --surface, --text ... come from PALETTES)
# ----------------------------------------------------------------------
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Lexend:wght@400;500;600;700;800&display=swap');

/* ---------- Base ---------- */
.stApp { background: var(--bg); color: var(--text); }
.stApp, .stApp p, .stApp label, .stApp input, .stApp table, .stApp dl, .stApp h1, .stApp h2, .stApp h3 { font-family: 'Lexend', 'Segoe UI', sans-serif; }
.stApp p, .stApp label { color: var(--text); }
.stApp h1, .stApp h2, .stApp h3 { color: var(--text); letter-spacing: -.02em; }
.stApp h3 { font-size: 1.15rem; font-weight: 600; padding: 0 0 .3rem; }
.block-container { max-width: 1360px; padding: 1.3rem 2rem 3rem; }
[data-testid="stHeader"], [data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="stExpandSidebarButton"] { display: none; }
.stApp [data-testid="stCaptionContainer"], .stApp [data-testid="stCaptionContainer"] p { color: var(--muted); opacity: 1; }
.stApp :focus-visible { outline: 3px solid #DD8A59; outline-offset: 2px; }

/* ---------- Background picture: the whole image, fixed behind the page ---------- */
.stApp { isolation: isolate; }
.stApp::before { content: ""; position: fixed; inset: 0; z-index: -1; background-size: 100% 100%; background-position: center; background-repeat: no-repeat; pointer-events: none; }

/* ---------- Top bar ---------- */
.st-key-topbar { background: #008080; border-radius: 22px; padding: .8rem 1.5rem; }
.st-key-topbar [data-testid="stHorizontalBlock"] { align-items: center; }
.st-key-topbar [data-testid="stMarkdownContainer"] { margin-bottom: 0; }
.st-key-topbar [data-testid="stElementContainer"], .st-key-topbar [data-testid="stRadioGroup"] { margin: 0; }
.st-key-topbar [data-testid="stRadio"], .st-key-topbar [data-testid="stRadio"] > div { width: 100%; }
.stApp .brand { color: #FFFFFF; font-size: 1.3rem; font-weight: 700; margin: 0; letter-spacing: -.02em; white-space: nowrap; }
.st-key-topbar [role="radiogroup"] { display: flex; flex-flow: row wrap; justify-content: center; gap: .4rem; }
.st-key-topbar [role="radiogroup"] > div { width: auto; }
.st-key-topbar [role="radiogroup"] label { padding: .6rem 1.15rem; border-radius: 999px; cursor: pointer; margin: 0; }
.st-key-topbar [role="radiogroup"] label p { color: #FFFFFF; font-weight: 500; white-space: nowrap; }
.st-key-topbar [role="radiogroup"] label:hover { background: rgba(255,255,255,.14); }
.st-key-topbar [role="radiogroup"] label:has(input:checked) { background: #F5EDBC; }
.st-key-topbar [role="radiogroup"] label:has(input:checked) p { color: #0B3333; font-weight: 600; }
.st-key-topbar [role="radiogroup"] label:has(input:focus-visible) { outline: 3px solid #EDBC8A; }
/* native radio circle hidden (old + new Streamlit markup) */
.st-key-topbar [data-testid="stRadioOption"] div:has(> [data-testid="stMarkdownContainer"]) > div:not([data-testid="stMarkdownContainer"]),
.st-key-topbar label[data-baseweb="radio"] > div:first-child { display: none; }
.st-key-topbar [data-testid="stCheckbox"] { display: flex; justify-content: flex-end; width: 100%; }
.st-key-topbar [data-testid="stElementContainer"]:has([data-testid="stCheckbox"]) { width: 100%; }
.st-key-topbar [data-testid="stCheckbox"] p { color: #FFFFFF; white-space: nowrap; }
[data-testid="stCheckbox"] label:has(input) > div:not([data-testid="stWidgetLabel"]):not(:last-child) { background: #0B3333; }
[data-testid="stCheckbox"] label:has(input:checked) > div:not([data-testid="stWidgetLabel"]):not(:last-child) { background: #CB572C; }

/* ---------- Page title ---------- */
.page-head { position: relative; padding: 1.3rem .3rem .7rem; }
.stApp .page-head h1, .stApp .page-head p, .page-head .corner { text-shadow: 0 0 14px var(--halo), 0 0 14px var(--halo), 0 0 26px var(--halo); }
.stApp .page-head h1 { font-size: clamp(2rem, 4.2vw, 3.2rem); font-weight: 700; line-height: 1.08; margin: 0; padding: 0; letter-spacing: -.035em; }
.stApp .page-head p { color: var(--muted); font-size: 1.05rem; margin: .5rem 0 0; }

.page-head .corner { position: absolute; right: .3rem; bottom: .7rem; color: var(--muted); font-family: 'Lexend', 'Segoe UI', sans-serif; font-size: .92rem; font-weight: 500; }

/* ---------- KPI band ---------- */
.band { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); border-radius: 22px; overflow: hidden; margin-bottom: .6rem; }
.seg { padding: 1.5rem 1.25rem 1.4rem; min-height: 158px; display: flex; flex-direction: column; box-sizing: border-box; }
.stApp .seg p { margin: 0; color: inherit; }
.stApp .seg .seg-label { font-size: .92rem; font-weight: 600; }
.stApp .seg .seg-value { font-size: clamp(1.35rem, 2.15vw, 2rem); font-weight: 700; letter-spacing: -.035em; line-height: 1.2; white-space: nowrap; margin: auto 0 .25rem; padding-top: .5rem; }
.stApp .seg .seg-note { font-size: .84rem; font-weight: 500; }

/* ---------- Cards and form ---------- */
[class*="st-key-card"], [data-testid="stForm"] { background: var(--glass); backdrop-filter: blur(5px); -webkit-backdrop-filter: blur(5px); border: 1px solid var(--edge) !important; border-radius: 22px; padding: 1.4rem 1.5rem; }

/* older Streamlit adds its own frame around bordered containers */
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [class*="st-key-card"]) { padding: 0; border: 0; }

/* ---------- Table ---------- */
.table-wrap { overflow-x: auto; }
.stApp .data-table { width: 100%; min-width: 520px; border-collapse: collapse; margin: 0; }
.stApp .data-table th, .stApp .data-table td { border: 0; border-top: 1px solid var(--border); padding: .65rem .8rem; color: var(--text); text-align: left; font-variant-numeric: tabular-nums; }
.stApp .data-table thead th { border-top: 0; color: var(--muted); font-weight: 500; }
.stApp .data-table .num { text-align: right; padding-right: 2.5rem; }
.stApp .data-table tbody tr:hover { background: var(--surface2); }
.rate { display: grid; grid-template-columns: 1fr 4rem; align-items: center; gap: .9rem; }
.rate-track { height: 12px; border-radius: 6px; background: var(--surface2); overflow: hidden; }
.rate-fill { height: 100%; border-radius: 6px; }
.rate span { text-align: right; font-weight: 600; color: var(--text); }

/* ---------- Prediction result ---------- */
.note { background: var(--surface2); border-radius: 16px; padding: 1.1rem 1.3rem; line-height: 1.6; color: var(--text); }
.risk { border-radius: 18px; padding: 1.2rem 1.4rem; margin-bottom: 1rem; }
.stApp .risk p { margin: 0; color: inherit; font-weight: 500; }
.stApp .risk .risk-level { font-size: 1.7rem; font-weight: 700; letter-spacing: -.03em; line-height: 1.2; }
.risk.low { background: #008080; color: #FFFFFF; }
.risk.medium { background: #EDBC8A; color: #0B3333; }
.risk.high { background: #C24F26; color: #FFFFFF; }
.facts { display: grid; grid-template-columns: auto 1fr; gap: .5rem 1rem; margin: 0 0 .6rem; }
.facts dt { color: var(--muted); font-weight: 400; }
.facts dd { margin: 0; text-align: right; font-weight: 600; color: var(--text); overflow-wrap: anywhere; }

/* ---------- Inputs and button (old + new Streamlit markup) ---------- */
div[data-baseweb="input"], div[data-baseweb="base-input"], div[data-baseweb="select"] > div, [data-testid="stNumberInputContainer"],
[data-testid="stDateInputField"], .react-aria-ComboBox > [role="group"] { background: var(--surface2) !important; border-color: var(--border) !important; }
div[data-baseweb="input"] input, div[data-baseweb="select"] div, [data-testid="stNumberInputContainer"] input,
[data-testid="stDateInputField"] *, .react-aria-ComboBox input, .react-aria-ComboBox button { color: var(--text) !important; -webkit-text-fill-color: var(--text); }
[data-testid="stNumberInputContainer"] button { background: var(--surface2); color: var(--text) !important; }
[data-testid="stNumberInputContainer"] button:disabled { opacity: .4; }
[data-testid="stSelectboxVirtualDropdown"], div[data-baseweb="popover"] ul { background: var(--surface) !important; border: 1px solid var(--border); }
[data-testid="stSelectboxVirtualDropdown"] [role="option"] *, div[data-baseweb="popover"] li { color: var(--text) !important; }
div[data-baseweb="popover"] li { background: var(--surface) !important; }
[data-testid="stSelectboxVirtualDropdown"] [role="option"]:is(:hover, [data-focused], [aria-selected="true"]) > div, div[data-baseweb="popover"] li:hover { background: var(--surface2) !important; }

/* ---------- Calendar: newer Streamlit ---------- */
[data-testid="stDateInputCalendar"] { background: var(--surface) !important; border: 1px solid var(--border); border-radius: 16px; }
[data-testid="stDateInputCalendar"] * { color: var(--text) !important; }
[data-testid="stDateInputCalendar"] td > div { border-radius: 50% !important; }
[data-testid="stDateInputCalendar"] td > div::before, [data-testid="stDateInputCalendar"] td > div::after { background: transparent !important; border-color: transparent !important; }
[data-testid="stDateInputCalendar"] [data-outside-month] { opacity: .4; }
[data-testid="stDateInputCalendar"] td > [data-hovered], [data-testid="stDateInputCalendar"] button[data-hovered] { background: var(--surface2) !important; }
[data-testid="stDateInputCalendar"] td > [data-selected] { background: #008080 !important; color: #FFFFFF !important; font-weight: 600; text-decoration: none !important; }
[data-testid="stDateInputHeaderPickerPopover"], [data-testid="stDateInputHeaderPickerPopover"] div { background: var(--surface) !important; border-color: var(--border) !important; }
[role="listbox"][id^="react-aria"] { background: var(--surface) !important; }
[role="listbox"][id^="react-aria"] [role="option"] { color: var(--text) !important; }
[role="listbox"][id^="react-aria"] > [role="option"]:is([data-hovered], [data-focused], [aria-selected="true"]) { background: var(--surface2) !important; }

/* ---------- Calendar: older Streamlit ---------- */
div[data-baseweb="popover"]:has([data-baseweb="calendar"], ul), div[data-baseweb="popover"]:has([data-baseweb="calendar"], ul) > div { background: var(--surface) !important; border-radius: 16px; }
div[data-baseweb="calendar"] { background: var(--surface) !important; border: 1px solid var(--border); border-radius: 16px; overflow: hidden; }
div[data-baseweb="calendar"] * { background-color: transparent !important; color: var(--text) !important; }
div[data-baseweb="calendar"] svg { fill: var(--text) !important; }
div[data-baseweb="calendar"] [role="gridcell"]::before, div[data-baseweb="calendar"] [role="gridcell"]::after { background-color: transparent !important; border-color: transparent !important; }
div[data-baseweb="calendar"] [role="gridcell"][aria-label]:hover::after { background-color: var(--surface2) !important; }
div[data-baseweb="calendar"] [role="gridcell"][aria-label^="Selected"], div[data-baseweb="calendar"] [role="gridcell"][aria-label^="Selected"] * { color: #FFFFFF !important; font-weight: 600; }
div[data-baseweb="calendar"] [role="gridcell"][aria-label^="Selected"]::after { background-color: #008080 !important; }

[data-testid="stFormSubmitButton"] button { background: #C24F26; border: 0; border-radius: 999px; padding: .8rem 1.8rem; }
[data-testid="stFormSubmitButton"] button:hover { background: #A84320; }
.stApp [data-testid="stFormSubmitButton"] button p { color: #FFFFFF; font-weight: 600; }

/* ---------- Data Story ---------- */
[class*="st-key-story_"] { border-top: 1px solid var(--border); padding: 2rem .3rem 1.4rem; }
/* one soft veil behind the story text, fading out at the sides, so no box is visible */
.stApp:has(.story-end)::after { content: ""; position: fixed; top: 0; bottom: 0; left: calc(50% - 760px); width: 1520px; z-index: -1; pointer-events: none;
  background: linear-gradient(90deg, transparent, var(--panel) 7%, var(--panel) 93%, transparent); }
[class*="st-key-story_"] [data-testid="stHorizontalBlock"] { align-items: center; }
.stApp .story-text h2, .stApp .story-end h2 { font-size: clamp(1.45rem, 2.3vw, 1.95rem); font-weight: 600; line-height: 1.22; padding: 0; margin: 0 0 .8rem; }
.stApp .story-text p, .stApp .story-end p { font-size: 1.05rem; line-height: 1.7; margin: 0; max-width: 68ch; }
.stApp .story-text p { color: var(--muted); }
.story-end { border-top: 1px solid var(--border); padding: 2.4rem .3rem 1rem; }
.points { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 2rem; padding: .6rem 0 1.4rem; }
.stApp .points h3 { font-size: 1.05rem; font-weight: 600; padding: 0; margin: 0 0 .45rem; letter-spacing: -.01em; }
.stApp .points p { color: var(--muted); font-size: .95rem; line-height: 1.6; margin: 0; }
.stApp .points a { color: var(--text); text-decoration: underline; }
.stApp .plan { margin-top: 1.6rem; min-width: 760px; }
.stApp .plan td { vertical-align: top; padding: 1rem .8rem; line-height: 1.5; font-size: .98rem; }
.stApp .plan td:first-child { width: 5rem; font-size: 1.3rem; font-weight: 600; color: var(--c1); line-height: 1.2; }
.stApp .story-end .story-note { color: var(--muted); font-size: .92rem; margin-top: 1.4rem; }

/* ---------- Smaller screens ---------- */
@media (min-width: 1001px) { .band.cols-6 { grid-template-columns: repeat(6, minmax(0, 1fr)); } }
@media (max-width: 760px) {
  .block-container { padding: .8rem .9rem 2rem; }
  .band { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .seg { min-height: 128px; padding: 1.1rem 1rem; }
  .seg:last-child:nth-child(odd) { grid-column: 1 / -1; }
  .st-key-topbar { padding: 1rem; }
  [class*="st-key-story_"] { padding: 1.5rem .2rem .8rem; }
  .page-head .corner { position: static; display: block; margin-top: .6rem; }
  .stApp::before { background-size: cover; }
  .points { grid-template-columns: minmax(0, 1fr); gap: 1.2rem; }
  .stApp .plan { min-width: 0; }
  .stApp .plan thead { display: none; }
  .stApp .plan tr { display: block; border-top: 1px solid var(--border); padding: .9rem 0; }
  .stApp .plan td, .stApp .plan td:first-child { display: block; width: auto; border: 0; padding: .15rem 0; }
  .stApp .plan td:last-child { color: var(--muted); }
  .stApp .plan td:last-child::before { content: "Track: "; }
  .st-key-topbar [role="radiogroup"] { justify-content: flex-start; gap: .2rem; }
  .st-key-topbar [role="radiogroup"] label { padding: .5rem .8rem; }
  .st-key-topbar [data-testid="stCheckbox"] { justify-content: flex-start; }
}
"""


# ----------------------------------------------------------------------
# HTML blocks (styled by the CSS above)
# ----------------------------------------------------------------------
def html(markup):
    st.markdown(markup, unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def background_uri(path, modified):
    """The background picture as a small WebP, ready to use inside CSS."""
    buffer = io.BytesIO()
    Image.open(path).convert("RGB").save(buffer, "WEBP", quality=90)
    return "data:image/webp;base64," + base64.b64encode(buffer.getvalue()).decode()


def load_css(p):
    variables = "".join(f"--{name}:{value};" for name, value in p.items())
    picture = ""
    if BACKGROUND_FILE:
        uri = background_uri(BACKGROUND_FILE, os.path.getmtime(BACKGROUND_FILE))
        picture = f".stApp::before {{ background-image: linear-gradient(var(--veil), var(--veil)), url('{uri}'); }}"
    html(f"<style>{CSS}\n:root {{{variables}}}\n{picture}</style>")


def page_header(title, subtitle, corner=""):
    """Page title, with an optional small note in the right corner."""
    note = f'<span class="corner">{escape(corner)}</span>' if corner else ""
    html(f'<header class="page-head"><h1>{escape(title)}</h1><p>{escape(subtitle)}</p>{note}</header>')


# (background, text) for each part of the KPI band
BAND = [
    ("#008080", "#FFFFFF"), ("#70A495", "#062626"), ("#B4C9A9", "#0B3333"),
    ("#F5EDBC", "#0B3333"), ("#EDBC8A", "#0B3333"), ("#DD8A59", "#062626"),
]


def kpi_band(items, colors=BAND):
    parts = "".join(
        f'<div class="seg" style="background:{bg};color:{fg}"><p class="seg-label">{escape(label)}</p>'
        f'<p class="seg-value">{escape(value)}</p><p class="seg-note">{escape(note)}</p></div>'
        for (label, value, note), (bg, fg) in zip(items, colors)
    )
    html(f'<section class="band cols-{len(items)}">{parts}</section>')


def rate_color(rate):
    """Teal for a low cancellation rate, orange to rust for a high one."""
    if rate < 30:
        return "#008080"
    if rate < 60:
        return "#EDBC8A"
    return "#CB572C"


def payment_table(pay):
    rows = "".join(
        f'<tr><td>{escape(str(r.payment_method))}</td><td class="num">{r.orders:,}</td>'
        f'<td><div class="rate"><div class="rate-track"><div class="rate-fill" '
        f'style="width:{r.cancel_rate}%;background:{rate_color(r.cancel_rate)}"></div></div>'
        f'<span>{r.cancel_rate:.1f}%</span></div></td></tr>'
        for r in pay.itertuples(index=False)
    )
    html(
        '<div class="table-wrap"><table class="data-table"><thead><tr><th>Payment Method</th>'
        '<th class="num">Orders</th><th style="width:55%">Cancellation Rate</th></tr></thead>'
        f'<tbody>{rows}</tbody></table></div>'
    )


# ----------------------------------------------------------------------
# Plot style
# ----------------------------------------------------------------------
def style_fig(fig, p, height=340, legend=False):
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=p["text"], family="Lexend, Segoe UI, sans-serif"),
        showlegend=legend,
        legend=dict(font=dict(color=p["text"])),
        hovermode="x unified",
        hoverlabel=dict(bgcolor=p["surface"], bordercolor=p["c1"], font=dict(color=p["text"])),
        barcornerradius=8,
        bargap=0.22,
    )
    fig.update_xaxes(gridcolor=p["grid"], zeroline=False, linecolor=p["grid"], tickfont=dict(color=p["muted"]))
    fig.update_yaxes(gridcolor=p["grid"], zeroline=False, tickfont=dict(color=p["muted"]))
    return fig


def show(fig):
    try:
        st.plotly_chart(fig, width="stretch")
    except TypeError:  # older Streamlit versions
        st.plotly_chart(fig, use_container_width=True)


def value_colors(values, p):
    """Colour each bar by its size along the palette: teal = small, rust = large."""
    scale = [p["low"] if c == "#F5EDBC" else c for c in SCALE]
    top = max(values) or 1
    return [scale[round(v / top * (len(scale) - 1))] for v in values]


# ----------------------------------------------------------------------
# Pages
# ----------------------------------------------------------------------
def page_overview(data, p):
    page_header("Business Overview", "Key numbers across the full order history", data["period"])
    kpi_band(data["kpis"])

    with st.container(border=True, key="card_sales"):
        st.subheader("Monthly Sales")
        fig = go.Figure(go.Scatter(
            x=data["labels"], y=data["sales"], mode="lines", name="Sales",
            line=dict(color=p["c1"], width=4, shape="spline", smoothing=0.6),
            fill="tozeroy", fillcolor=rgba(p["c1"], 0.22),
            hovertemplate="Rs %{y:,.0f}<extra></extra>",
        ))
        best = data["sales"].index(max(data["sales"]))
        fig.add_trace(go.Scatter(
            x=[data["labels"][best]], y=[data["sales"][best]], mode="markers+text",
            marker=dict(size=14, color=p["c2"]),
            text=[f"{money(data['sales'][best])}   "], textposition="middle left",
            textfont=dict(size=15, color=p["text"]), hoverinfo="skip",
        ))
        fig.update_yaxes(tickprefix="Rs ", tickformat=".2s")
        show(style_fig(fig, p, height=360))

    with st.container(border=True, key="card_orders"):
        st.subheader("Monthly Orders")
        fig = go.Figure(go.Bar(
            x=data["labels"], y=data["orders"], name="Orders",
            marker_color=value_colors(data["orders"], p),
            hovertemplate="%{y:,} orders<extra></extra>",
        ))
        show(style_fig(fig, p, height=300))


def page_insights(data, p):
    page_header("Sales & Customer Insights", "Trends, top categories, payment methods and customer behaviour")
    kpi_band([
        ("Repeat Customers", f"{data['repeat_rate']}%", "Placed more than one order"),
        ("Avg. Orders per Customer", f"{data['avg_orders']}", "Across all customers"),
        ("Payment Methods", f"{len(data['pay'])}", "With 100+ orders"),
    ], [BAND[0], BAND[3], BAND[5]])

    left, right = st.columns([1.15, 1])
    with left, st.container(border=True, key="card_categories"):
        st.subheader("Top Categories by Revenue")
        fig = go.Figure(go.Bar(
            x=data["cat_values"], y=data["cat_labels"], orientation="h",
            marker_color=value_colors(data["cat_values"], p),
            hovertemplate="Rs %{x:,.0f}<extra></extra>",
        ))
        fig.update_xaxes(tickprefix="Rs ", tickformat=".2s")
        fig.update_yaxes(autorange="reversed")
        style_fig(fig, p, height=400)
        fig.update_layout(hovermode="y unified")
        show(fig)

    with right, st.container(border=True, key="card_share"):
        st.subheader("Payment Method Share")
        pay = data["pay"]
        # (slice colour, text colour inside the slice)
        slices = [
            ("#008080", "#FFFFFF"), ("#CB572C", "#FFFFFF"), ("#70A495", "#062626"), ("#EDBC8A", "#062626"),
            ("#DD8A59", "#062626"), ("#B4C9A9", "#062626"), ("#E3D582", "#062626"), ("#3F9A96", "#062626"),
            ("#E9A57F", "#062626"), ("#8FB8AE", "#062626"), ("#A84320", "#FFFFFF"), ("#D3DFC9", "#062626"),
            ("#C9A15E", "#062626"), ("#5C8577", "#FFFFFF"), ("#F0D3B3", "#062626"),
        ]
        fig = go.Figure(go.Pie(
            labels=pay["payment_method"], values=pay["orders"], hole=0.58, sort=False, direction="clockwise",
            marker=dict(colors=[s[0] for s in slices], line=dict(color=p["surface"], width=3)),
            textinfo="percent", textposition="inside",
            insidetextfont=dict(color=[slices[i % len(slices)][1] for i in range(len(pay))]),
        ))
        style_fig(fig, p, height=400, legend=True)
        fig.update_layout(hovermode="closest", uniformtext=dict(minsize=11, mode="hide"))
        show(fig)

    left, right = st.columns([1, 1.15])
    with left, st.container(border=True, key="card_frequency"):
        st.subheader("Customer Order Frequency")
        fig = go.Figure(go.Bar(
            x=data["cust_labels"], y=data["cust_values"], marker_color=value_colors(data["cust_values"], p),
            hovertemplate="%{y:,} customers<extra></extra>",
        ))
        fig.update_xaxes(type="category", title_text="Orders placed", title_font=dict(color=p["muted"]))
        show(style_fig(fig, p))

    with right, st.container(border=True, key="card_trend"):
        st.subheader("Cancellation Rate Trend")
        fig = go.Figure(go.Scatter(
            x=data["trend_labels"], y=data["trend_values"], mode="lines+markers",
            line=dict(color=p["c2"], width=4, shape="spline", smoothing=0.6), marker=dict(size=8),
            fill="tozeroy", fillcolor=rgba(p["c2"], 0.16),
            hovertemplate="%{y:.1f}%<extra></extra>",
        ))
        fig.update_yaxes(ticksuffix="%", rangemode="tozero")
        show(style_fig(fig, p))

    with st.container(border=True, key="card_payments"):
        st.subheader("Payment Method Performance")
        payment_table(data["pay"])


def risk_level(prob):
    if prob < 0.30:
        return "Low"
    if prob < 0.60:
        return "Medium"
    return "High"


def build_model_row(model, v):
    row = {
        "grand_total": v["grand_total"],
        "qty_ordered": v["qty_ordered"],
        "payment_method": v["payment_method"],
        "year": v["order_date"].year,
        "month": v["order_date"].month,
        "order_day": v["order_date"].day,
        "order_weekday": v["order_date"].weekday(),
        "order_hour": v["order_hour"],
        "customer_tenure_days": v["customer_tenure_days"],
        "total_items": v["total_items"],
        "avg_item_price": v["grand_total"] / v["total_items"],
        "total_discount": v["total_discount"],
        "unique_categories": v["unique_categories"],
        "unique_products": v["unique_products"],
    }
    return pd.DataFrame([row])[list(model.feature_names_in_)]


def page_predict(payments, p):
    page_header("Order Cancellation Prediction", "Enter the order details to see how likely the order is to be canceled")

    model = load_cancel_model(MODEL_FILE)
    form_col, result_col = st.columns([1.6, 1])

    with form_col:
        with st.form("predict_form"):
            c1, c2 = st.columns(2)
            order_date = c1.date_input("Order date", value=date.today())
            order_hour = c2.number_input("Order hour (0 - 23)", min_value=0, max_value=23, value=14, step=1)
            grand_total = c1.number_input("Order total (Rs)", min_value=1.0, value=2500.0, step=100.0)
            total_discount = c2.number_input("Total discount (Rs)", min_value=0.0, value=0.0, step=50.0)
            qty_ordered = c1.number_input("Total quantity", min_value=1, value=2, step=1)
            total_items = c2.number_input("Number of items", min_value=1, value=2, step=1)
            unique_products = c1.number_input("Unique products", min_value=1, value=2, step=1)
            unique_categories = c2.number_input("Unique categories", min_value=1, value=1, step=1)
            tenure = c1.number_input("Customer tenure (days)", min_value=0, value=180, step=10)
            default_idx = payments.index("cod") if "cod" in payments else 0
            payment = c2.selectbox("Payment method", payments, index=default_idx)
            submitted = st.form_submit_button("Check Cancellation Risk")

        if submitted:
            values = dict(
                order_date=order_date, order_hour=int(order_hour), grand_total=float(grand_total),
                total_discount=float(total_discount), qty_ordered=int(qty_ordered),
                total_items=int(total_items), unique_products=int(unique_products),
                unique_categories=int(unique_categories), customer_tenure_days=float(tenure),
                payment_method=payment,
            )
            prob = float(model.predict_proba(build_model_row(model, values))[0, 1])
            st.session_state["prediction"] = {"prob": prob, "values": values}

    with result_col, st.container(border=True, key="card_result"):
        st.subheader("Prediction Result")
        result = st.session_state.get("prediction")
        if not result:
            html('<div class="note">Fill in the order details and press the button. '
                 'The model will estimate the cancellation risk.</div>')
            return

        prob, v = result["prob"], result["values"]
        level = risk_level(prob)
        gauge = go.Figure(go.Indicator(
            mode="gauge+number", value=prob * 100,
            number=dict(suffix="%", font=dict(color=p["text"])),
            gauge=dict(
                axis=dict(range=[0, 100], tickcolor=p["muted"], tickfont=dict(color=p["muted"])),
                bar=dict(color={"Low": p["c1"], "Medium": "#DD8A59", "High": p["c2"]}[level], thickness=0.55),
                bgcolor=p["surface2"], borderwidth=0,
                steps=[
                    dict(range=[0, 30], color=rgba("#70A495", 0.35)),
                    dict(range=[30, 60], color=rgba("#EDBC8A", 0.45)),
                    dict(range=[60, 100], color=rgba("#CB572C", 0.30)),
                ],
            ),
        ))
        gauge.update_layout(height=230, margin=dict(l=36, r=36, t=30, b=10),
                            paper_bgcolor="rgba(0,0,0,0)", font=dict(color=p["text"]))
        show(gauge)

        html(f'<div class="risk {level.lower()}"><p class="risk-level">{level} risk</p>'
             f'<p>{prob * 100:.1f}% chance of cancellation</p></div>')
        facts = [
            ("Order total", money(v["grand_total"])), ("Payment", v["payment_method"]),
            ("Items", v["total_items"]), ("Discount", money(v["total_discount"])),
        ]
        rows = "".join(f"<dt>{k}</dt><dd>{escape(str(val))}</dd>" for k, val in facts)
        html(f'<dl class="facts">{rows}</dl>')
        st.caption("Low: under 30%  |  Medium: 30 to 60%  |  High: over 60%")


# ----------------------------------------------------------------------
# Data Story: one calm page. Grey everywhere, teal only on the point being made.
# ----------------------------------------------------------------------
def chart_novembers(s, p):
    colors = [p["hi"] if m.startswith("2016-11") or m.startswith("2017-11") else p["soft"] for m in s["months"]]
    fig = go.Figure(go.Bar(x=s["months"], y=s["placed"], marker_color=colors,
                           hovertemplate="%{y:,} orders<extra></extra>"))
    for m, name in (("2016-11", "Nov 2016"), ("2017-11", "Nov 2017")):
        fig.add_annotation(x=m, y=s["placed"][s["months"].index(m)], text=f"<b>{name}</b>",
                           showarrow=False, yshift=16, font=dict(size=14, color=p["text"]))
    return style_fig(fig, p, height=310)


def chart_two_years(s, p):
    fig = go.Figure()
    for year, color, width in ((2016, p["soft"], 4), (2017, p["hi"], 5)):
        values = s["nov_daily"][year]
        fig.add_trace(go.Scatter(
            x=list(range(1, 31)), y=values, mode="lines", name=f"November {year}",
            line=dict(color=color, width=width, shape="spline", smoothing=0.5),
            fill="tozeroy", fillcolor=rgba(color, 0.18), hovertemplate="Rs %{y:,.0f}",
        ))
    fig.update_xaxes(title_text="Day of November", title_font=dict(color=p["muted"]), dtick=5)
    fig.update_yaxes(tickprefix="Rs ", tickformat=".2s")
    style_fig(fig, p, height=310, legend=True)
    fig.update_layout(legend=dict(orientation="h", y=1.16, x=0, font=dict(size=14)))
    return fig


def chart_phones(s, p):
    names, items, sales = s["cat_names"], s["cat_items"], s["cat_sales"]
    fig = go.Figure()
    for name, a, b in zip(names, items, sales):
        fig.add_trace(go.Scatter(x=[a, b], y=[name, name], mode="lines", showlegend=False, hoverinfo="skip",
                                 line=dict(color=p["border"], width=4)))
    for label, values, color in (("Share of items sold", items, p["soft"]), ("Share of money earned", sales, p["hi"])):
        fig.add_trace(go.Scatter(x=values, y=names, mode="markers", name=label,
                                 marker=dict(size=15, color=color), hovertemplate="%{x:.0f}%"))
    fig.update_xaxes(ticksuffix="%", rangemode="tozero")
    fig.update_yaxes(autorange="reversed")
    style_fig(fig, p, height=310, legend=True)
    fig.update_layout(hovermode="y unified", legend=dict(orientation="h", y=1.16, x=0, font=dict(size=14)))
    return fig


def chart_canceled(s, p):
    fig = go.Figure()
    for label, values, color in (("Completed", s["month_sold"], p["soft"]), ("Canceled", s["month_lost"], p["hi"])):
        fig.add_trace(go.Bar(x=s["months"], y=values, name=label, marker_color=color,
                             hovertemplate="Rs %{y:,.0f}"))
    fig.update_yaxes(tickprefix="Rs ", tickformat=".2s")
    style_fig(fig, p, height=310, legend=True)
    fig.update_layout(barmode="stack", barcornerradius=0,
                      legend=dict(orientation="h", y=1.16, x=0, font=dict(size=14), traceorder="normal"))
    return fig


def chart_payments(s, p):
    pay = s["pay"]
    fig = go.Figure(go.Bar(
        x=pay["cancel_rate"], y=pay["payment_method"], orientation="h",
        marker_color=[p["hi"] if m == "cod" else p["soft"] for m in pay["payment_method"]],
        text=[f"{v:.0f}%" for v in pay["cancel_rate"]], textposition="outside", cliponaxis=False,
        textfont=dict(size=15, color=p["text"]), hovertemplate="%{x:.1f}% canceled<extra></extra>",
    ))
    fig.update_xaxes(visible=False, range=[0, 116])
    fig.update_yaxes(autorange="reversed", tickfont=dict(size=14))
    style_fig(fig, p, height=310)
    fig.update_layout(hovermode="closest")
    return fig


def chart_buyers(s, p):
    fig = go.Figure(go.Scatter(
        x=list(range(0, 101)), y=s["buyer_curve"], mode="lines", line=dict(color=p["soft"], width=4),
        fill="tozeroy", fillcolor=rgba(p["soft"], 0.25),
        hovertemplate="Top %{x}% of buyers: %{y:.0f}% of sales<extra></extra>",
    ))
    y10 = s["buyer_curve"][10]
    fig.add_trace(go.Scatter(x=[10], y=[y10], mode="markers", marker=dict(size=18, color=p["hi"]), hoverinfo="skip"))
    fig.add_annotation(x=10, y=y10, text=f"<b>Top 10%: {y10:.0f}% of sales</b>", showarrow=False,
                       xanchor="left", xshift=18, yshift=-14, font=dict(size=15, color=p["text"]))
    fig.update_xaxes(title_text="Buyers, biggest spenders first", ticksuffix="%", title_font=dict(color=p["muted"]))
    fig.update_yaxes(title_text="Share of all sales", ticksuffix="%", range=[0, 104], title_font=dict(color=p["muted"]))
    style_fig(fig, p, height=310)
    fig.update_layout(hovermode="closest")
    return fig


def chart_new_buyers(s, p):
    colors = [p["hi"] if m in ("2016-11", "2017-11") else p["soft"] for m in s["months"]]
    fig = go.Figure(go.Bar(x=s["months"], y=s["new_buyers"], marker_color=colors,
                           hovertemplate="%{y:,} new buyers<extra></extra>"))
    return style_fig(fig, p, height=310)


def chart_order_size(s, p):
    names = ["Under Rs 1,000", "Rs 1,000 to 5,000", "Rs 5,000 to 25,000", "Above Rs 25,000"]
    fig = go.Figure(go.Bar(
        x=s["band_share"], y=names, orientation="h", marker_color=[p["soft"]] * 3 + [p["hi"]],
        text=[f"{v:.0f}%" for v in s["band_share"]], textposition="outside", cliponaxis=False,
        textfont=dict(size=15, color=p["text"]), hovertemplate="%{x:.1f}% of canceled value<extra></extra>",
    ))
    fig.update_xaxes(visible=False, range=[0, max(s["band_share"]) * 1.2])
    fig.update_yaxes(autorange="reversed", tickfont=dict(size=14))
    style_fig(fig, p, height=280)
    fig.update_layout(hovermode="closest")
    return fig


def points(items):
    """Short titled notes side by side."""
    return '<div class="points">' + "".join(f"<div><h3>{t}</h3><p>{d}</p></div>" for t, d in items) + "</div>"


def november_reasons(s):
    return points([
        ("Black Friday sales", "The three busiest days were all Fridays: 25 November 2016, and 17 and 24 November 2017. "
         "Online stores across Pakistan ran big sales around these dates, under names like Black, White and "
         '<a href="https://www.dawn.com/news/1372743" target="_blank">Blessed Friday</a>.'),
        ("Real discounts", f'In November 2017, {s["disc_nov"]:.0f}% of items carried a discount. Outside the two '
         f'Novembers it was {s["disc_other"]:.0f}%.'),
        ("First-time buyers", f'{s["new_share"]:.0f}% of the people who ordered in November 2017 do not appear '
         "in any earlier month of the data. The sale brought in new people."),
        ("Bigger purchases", f'Phones and tablets made {s["phones17"]:.0f}% of sales in November 2017, up from '
         f'{s["phones16"]:.0f}% a year earlier. Shoppers seem to save big purchases for the sale.'),
    ])


def cancel_actions(s):
    return points([
        ("Make online payment easier", "Let a shopper retry a failed payment, or switch to another method, without "
         f'starting a new order. Check {s["worst_pay"]} first: {s["worst_rate"]:.0f}% of its orders were canceled.'),
        ("Call before big orders ship", "Confirm every order above Rs 25,000 by phone or WhatsApp the same day. Cash on "
         f'delivery does not solve this one: {s["big_cod_cancel"]:.0f}% of these orders were canceled even then.'),
        ("Stop repeat orders", f'{s["repeat_share"]:.0f}% of canceled orders were copies: same person, same day, same '
         "amount. Show “you already have this order” before accepting another."),
        ("Look at risky orders early", "Use the Cancellation Risk page to check an order, and contact the customer "
         "before the parcel is packed."),
    ])


RECOMMENDATIONS_HEAD = ("Priority", "What to do", "Why", "How to know it worked")


def recommendations(s):
    rows = [
        ("Fix online payments", f'About {round(s["other_cancel"] / 10)} in 10 orders without cash on delivery are canceled',
         "Cancellation rate of each payment method, every week"),
        ("Confirm orders above Rs 25,000", f'They hold {s["band_share"][3]:.0f}% of all canceled value, in only '
         f'{s["big_orders"]:.0f}% of canceled orders', "Share of big orders completed"),
        ("Plan November from September", f'Two Novembers made {s["nov_share"]:.0f}% of all sales. Stock, couriers and '
         "payment systems need to carry five times the usual orders", "Late deliveries and items out of stock in sale week"),
        ("Bring November’s new buyers back", f'Only {s["came_back"]:.0f}% of the people who first ordered in November '
         "2017 ordered again in a later month. Send them an offer in December", "Second orders from new buyers"),
        ("Reward the biggest buyers", f'One buyer in ten makes {s["buyer_curve"][10]:.0f}% of sales. Give them early sale '
         "access and faster support", "How many of them order again each quarter"),
    ]
    head = "".join(f"<th>{h}</th>" for h in RECOMMENDATIONS_HEAD)
    body = "".join(
        f"<tr><td>{i}</td><td><strong>{what}</strong></td><td>{why}</td><td>{check}</td></tr>"
        for i, (what, why, check) in enumerate(rows, 1)
    )
    return (f'<div class="table-wrap"><table class="data-table plan"><thead><tr>{head}</tr></thead>'
            f"<tbody>{body}</tbody></table></div>")


def story_parts(s):
    """(headline, one short paragraph, chart title, chart, extra notes under it)"""
    day = f'{s["best_day"].day} {s["best_day"]:%B %Y}'
    return [
        (f'Two Novembers brought {s["nov_share"]:.0f}% of all sales',
         "Most months were calm. Then the November sales arrived, and orders jumped to about five times the usual.",
         "Orders placed each month", chart_novembers, ""),
        (f'The second November earned {s["nov_growth"]:.1f} times the first',
         f'The number of completed orders was almost the same, but each order was worth far more. The biggest '
         f'day was {day}, with {money(s["best_day_sales"])} in sales.', "Sales on each day of November", chart_two_years, ""),
        ("Why was November so busy?",
         "The data points to four reasons. The clearest one is the Black Friday sale season, which also brought in "
         "many people who had never ordered before.", "New buyers each month", chart_new_buyers, november_reasons(s)),
        ("Phones earned almost half of the money",
         f'Mobiles and tablets were only {s["cat_items"][0]:.0f}% of the items sold, yet they made '
         f'{s["cat_sales"][0]:.0f}% of the sales. Men’s fashion was the other way round.', "Share of items sold and money earned, by category", chart_phones, ""),
        ("But more was canceled than sold",
         f'Orders worth {money(s["lost"])} were canceled. That is {s["lost"] / s["sold"]:.1f} times the '
         f'{money(s["sold"])} that was completed.', "Order value each month", chart_canceled, ""),
        ("Cash on delivery orders mostly went through",
         f'Only about 1 in 10 was canceled. With all the other payment methods together, it was about '
         f'{round(s["other_cancel"] / 10)} in 10.', "Orders canceled, by payment method", chart_payments, ""),
        ("Can cancellations be prevented?",
         f'Many of them, yes. {s["bought_share"]:.0f}% of canceled orders came from someone who completed another order '
         "the same day, which suggests they wanted to buy and something got in the way. Most of the lost money sits in big orders.",
         "Canceled value, by order size", chart_order_size, cancel_actions(s)),
        ("And a few buyers carried the store",
         f'One buyer in ten brought in {s["buyer_curve"][10]:.0f}% of all sales.', "How much of the sales the biggest buyers made", chart_buyers, ""),
    ]


def page_story(s, p):
    light = p["bg"] == PALETTES["light"]["bg"]
    p = {**p, "hi": "#008080" if light else "#7CC4BC", "soft": "#C3CBC2" if light else "#4C6F6C"}
    page_header("The story behind the orders",
                f'{sum(s["placed"]):,} orders, from July 2016 to August 2018')

    for number, (headline, text, title, chart, notes) in enumerate(story_parts(s)):
        with st.container(key=f"story_{number}"):
            left, right = st.columns([1, 1.7], gap="large")
            with left:
                html(f'<div class="story-text"><h2>{headline}</h2><p>{text}</p></div>')
            with right:
                st.caption(title)
                show(chart(s, p))
            if notes:
                html(notes)

    html(
        '<div class="story-end"><h2>Strategic recommendations</h2>'
        "<p>Five steps, most urgent first. After removing repeat orders, and people who bought anyway the same day, "
        f'about {money(s["really_lost"])} of canceled orders was not replaced. Winning back one rupee in ten of that would '
        f'add {money(s["really_lost"] / 10)}.</p>{recommendations(s)}'
        '<p class="story-note">What the data cannot tell us: no reason is recorded when an order is canceled, so the '
        "causes here are read from patterns. Asking for a reason at the time of canceling would settle it. Also, after "
        f'May 2018 almost no order is marked complete ({s["last_done"]} in the final three months) while '
        f'{s["last_received"]:,} are marked “received”, which may be a change in how orders were recorded.</p></div>'
    )


# ----------------------------------------------------------------------
# App
# ----------------------------------------------------------------------
PAGES = ["Business Overview", "Sales & Customers", "Cancellation Risk", "Data Story"]

with st.container(key="topbar"):
    brand_col, nav_col, mode_col = st.columns([1.1, 3, 0.8])
    with brand_col:
        html('<p class="brand">E-Commerce Analytics</p>')
    with nav_col:
        page = st.radio("Navigate", PAGES, horizontal=True, label_visibility="collapsed")
    with mode_col:
        dark = st.toggle("Dark mode", value=False)

palette = PALETTES["dark" if dark else "light"]
load_css(palette)

if DATA_FILE is None or MODEL_FILE is None:
    st.error(
        "Data files not found. Put these two files in the same folder as app.py:\n\n"
        "- Pakistan_Ecommerce_Cleaned.csv\n- order_cancellation_model.pkl"
    )
    st.stop()

overview_data, insights_data, payment_options, story_data = load_everything(DATA_FILE, os.path.getmtime(os.path.abspath(__file__)))

if page == "Business Overview":
    page_overview(overview_data, palette)
elif page == "Sales & Customers":
    page_insights(insights_data, palette)
elif page == "Cancellation Risk":
    page_predict(payment_options, palette)
else:
    page_story(story_data, palette)