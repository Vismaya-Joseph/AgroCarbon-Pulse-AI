"""
AgroCarbon Pulse AI - WITH ML + WEATHER INTEGRATION
=====================================================
Changes from previous version:
- Added ML-powered price prediction (Random Forest)
- Added live weather widget in sidebar (OpenWeatherMap)
- Added Weather page with crop-specific farming advice
- Weather button added to Home page modules

Files needed in your project folder:
  app.py, train_model.py, ml_price_model.py, weather.py
  crop_models.pkl (auto-created by train_model.py)

secrets.toml additions needed:
  [openweather]
  api_key = "YOUR_OPENWEATHERMAP_KEY"
"""

import streamlit as st
import pandas as pd
import numpy as np
import os
from datetime import datetime
import matplotlib.pyplot as plt
from supabase import create_client, Client
from ml_price_model import MLPriceModel
from weather import get_weather, get_farm_advice, weather_emoji

# ===========================================================================
# MALAYALAM TRANSLATIONS
# ===========================================================================
TRANSLATIONS = {
    "English": {
        "app_title": "AgroCarbon Pulse AI",
        "app_subtitle": "Integrated Price Forecasting & Carbon Credit System",
        "step1": "STEP 1: Identification",
        "step2": "STEP 2: Intelligence Modules",
        "create_profile": "Create / Edit Profile",
        "price_prediction": "Price Prediction",
        "waste_reuse": "Waste Reuse",
        "carbon_credit": "Carbon Credit",
        "weather_advisor": "Weather Advisor",
        "summary_report": "Summary Report",
        "locked": "LOCKED",
        "ready": "Ready",
        "unlock_msg": "Complete Step 1 to unlock these buttons.",
        "system_status": "System Status",
        "farmer_active": "FARMER ACTIVE",
        "system_ready": "System Ready",
        "user": "User",
        "admin_access": "Admin Access",
        "reset_app": "RESET APP",
    },
    "മലയാളം": {  # Malayalam
        "app_title": "അഗ്രോകാർബൺ പൾസ് AI",
        "app_subtitle": "സമഗ്ര വില പ്രവചനവും കാർബൺ ക്രെഡിറ്റ് സംവിധാനവും",
        "step1": "ഘട്ടം 1: തിരിച്ചറിയൽ",
        "step2": "ഘട്ടം 2: ബുദ്ധിമത്ത മൊഡ്യൂളുകൾ",
        "create_profile": "പ്രൊഫൈൽ സൃഷ്ടിക്കുക / തിരുത്തുക",
        "price_prediction": "വില പ്രവചനം",
        "waste_reuse": "മാലിന്യ പുനരുപയോഗം",
        "carbon_credit": "കാർബൺ ക്രെഡിറ്റ്",
        "weather_advisor": "കാലാവസ്ഥ ഉപദേശകൻ",
        "summary_report": "സംഗ്രഹ റിപ്പോർട്ട്",
        "locked": "പൂട്ടിയത്",
        "ready": "തയ്യാർ",
        "unlock_msg": "ഈ ബട്ടണുകൾ അൺലോക്ക് ചെയ്യാൻ ഘട്ടം 1 പൂർത്തിയാക്കുക.",
        "system_status": "സിസ്റ്റം നില",
        "farmer_active": "കർഷകൻ സജീവം",
        "system_ready": "സിസ്റ്റം തയ്യാർ",
        "user": "ഉപയോക്താവ്",
        "admin_access": "അഡ്മിൻ ആക്സസ്",
        "reset_app": "ആപ്പ് റീസെറ്റ് ചെയ്യുക",
    }
}

def t(key: str) -> str:
    """Get translation for current language"""
    lang = st.session_state.get("language", "English")
    return TRANSLATIONS.get(lang, TRANSLATIONS["English"]).get(key, key)

# ===========================================================================
# 1. SETUP
# ===========================================================================
st.set_page_config(
    page_title="AgroCarbon Pulse AI",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Session State Initialization ---
if 'current_page'    not in st.session_state: st.session_state.current_page    = "Home"
if 'land_size'       not in st.session_state: st.session_state.land_size       = 2.0
if 'system_unlocked' not in st.session_state: st.session_state.system_unlocked = False
if 'admin_logged_in' not in st.session_state: st.session_state.admin_logged_in = False
if 'farmer_name'     not in st.session_state: st.session_state.farmer_name     = "Guest"
if 'farmer_loc'      not in st.session_state: st.session_state.farmer_loc      = "Unknown"
if 'farmer_id'       not in st.session_state: st.session_state.farmer_id       = None
if 'language'        not in st.session_state: st.session_state.language        = "English"  # NEW


def navigate_to(page_name):
    st.session_state.current_page = page_name
    st.rerun()


# ===========================================================================
# 2. CSS STYLING
# ===========================================================================
st.markdown("""
<style>
    [data-testid="stAppViewContainer"] { background-color: #FFFFFF !important; }
    [data-testid="stHeader"]           { background-color: rgba(0,0,0,0) !important; }

    p, h2, h3, h4, h5, h6, li, label { color: #004D40 !important; }

    .stTextInput label, .stNumberInput label, .stSelectbox label {
        color: #000000 !important;
        font-weight: 800 !important;
    }

    button {
        background-color: #C8E6C9 !important;
        color: #004D40 !important;
        border: 2px solid #66BB6A !important;
        border-radius: 10px !important;
        font-weight: bold !important;
    }
    button:hover {
        background-color: #A5D6A7 !important;
        color: #000000 !important;
        transform: scale(1.02);
    }
    [data-testid="stFormSubmitButton"] > button {
        background-color: #C8E6C9 !important;
        width: 100%;
    }

    div[data-baseweb="select"] > div {
        background-color: #C8E6C9 !important;
        color: #004D40 !important;
        border: 2px solid #66BB6A !important;
    }
    div[data-baseweb="select"] span { color: #004D40 !important; }
    div[data-baseweb="select"] svg  { fill:  #004D40 !important; }

    section[data-testid="stSidebar"] {
        background-color: #F1F8E9 !important;
        border-right: 2px solid #C5E1A5;
    }
    section[data-testid="stSidebar"] h1 { color: #004D40 !important; }
    button[kind="header"]                { background-color: transparent !important; color: #000000 !important; }
    div[data-testid="collapsedControl"] svg { fill: #000000 !important; }

    input {
        background-color: #FFFFFF !important;
        color: #000000 !important;
        border: 2px solid #4CAF50 !important;
    }
    div[data-baseweb="text-area"] textarea {
        background-color: #F1F8E9 !important;
        color: #004D40 !important;
        border: 2px solid #4CAF50 !important;
    }
    ul[data-baseweb="menu"]            { background-color: #FFFFFF !important; }
    li[data-baseweb="option"]          { color: #000000 !important; background-color: #FFFFFF !important; }
    li[data-baseweb="option"]:hover    { background-color: #C8E6C9 !important; }
</style>
""", unsafe_allow_html=True)


# ===========================================================================
# 3. SUPABASE CLIENT
# ===========================================================================
TABLE = "farmers"   # Define table name first

@st.cache_resource
def get_supabase_client() -> Client:
    try:
        url = st.secrets["supabase"]["url"]
        key = st.secrets["supabase"]["key"]
        client = create_client(url, key)
        # Test connection with a simple query
        try:
            result = client.table("farmers").select("id").limit(1).execute()
            # Connection successful - no warning needed
        except Exception as e:
            # Show detailed error for debugging
            error_msg = str(e)
            st.warning(
                f"⚠️ Cannot connect to database.\n\n"
                f"**Error details:** {error_msg}\n\n"
                f"**Common fixes:**\n"
                f"1. Check if table 'farmers' exists in Supabase\n"
                f"2. Verify you're using the **anon** key (not service_role)\n"
                f"3. Check Row Level Security policies are enabled\n\n"
                f"The app will work in limited offline mode."
            )
        return client
    except KeyError as e:
        st.error(
            f"⚠️ Supabase credentials missing: {e}\n\n"
            "Create `.streamlit/secrets.toml` with:\n"
            "```\n[supabase]\nurl = '...'\nkey = '...'\n```"
        )
        st.stop()
    except Exception as e:
        st.error(f"⚠️ Database initialization error: {e}")
        st.stop()

supabase: Client = get_supabase_client()


# ===========================================================================
# 4. ML MODEL  ← NEW
# ===========================================================================
@st.cache_resource
def load_price_model():
    """
    Load the trained ML model once and cache it.
    If crop_models.pkl is missing, show a clear error message.
    """
    try:
        return MLPriceModel("crop_models.pkl")
    except FileNotFoundError:
        st.error(
            "⚠️ ML model not found!\n\n"
            "Please run this in your terminal first:\n"
            "```\npython train_model.py\n```"
        )
        st.stop()

price_model = load_price_model()


# ===========================================================================
# 5. WEATHER API KEY
# ===========================================================================
def get_weather_key() -> str | None:
    """
    Load OpenWeatherMap API key from secrets.toml.
    Returns None if not configured — weather will show a setup message.
    """
    try:
        return st.secrets["openweather"]["api_key"]
    except (KeyError, Exception):
        return None

WEATHER_API_KEY = get_weather_key()
class Database:

    def save(self, name: str, loc: str, land: float) -> dict | None:
        try:
            res = (
                supabase.table(TABLE)
                .insert({
                    "name":        name,
                    "location":    loc,
                    "land_size":   land,
                    "date_joined": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                })
                .execute()
            )
            return res.data[0] if res.data else None
        except Exception as e:
            st.error(f"Save error: {e}")
            return None

    def update(self, farmer_id: int, name: str, loc: str, land: float) -> bool:
        try:
            supabase.table(TABLE).update(
                {"name": name, "location": loc, "land_size": land}
            ).eq("id", farmer_id).execute()
            return True
        except Exception as e:
            st.error(f"Update error: {e}")
            return False

    def farmer_exists(self, name: str) -> dict | None:
        try:
            res = (
                supabase.table(TABLE)
                .select("*")
                .ilike("name", name)
                .limit(1)
                .execute()
            )
            return res.data[0] if res.data else None
        except Exception as e:
            st.error(f"Lookup error: {e}")
            return None

    def fetch_all(self) -> pd.DataFrame:
        try:
            res = supabase.table(TABLE).select("*").execute()
            return pd.DataFrame(res.data) if res.data else pd.DataFrame()
        except Exception as e:
            st.error(f"Fetch error: {e}")
            return pd.DataFrame()

    def fetch_filtered(self, village="", name="", min_land=0.0) -> pd.DataFrame:
        try:
            q = supabase.table(TABLE).select("*")
            if village.strip(): q = q.ilike("location", f"%{village}%")
            if name.strip():    q = q.ilike("name",     f"%{name}%")
            if min_land > 0:    q = q.gte("land_size",  min_land)
            res = q.execute()
            return pd.DataFrame(res.data) if res.data else pd.DataFrame()
        except Exception as e:
            st.error(f"Filter error: {e}")
            return pd.DataFrame()


# ===========================================================================
# 6. BUSINESS LOGIC (Carbon + Waste only — Price is now handled by ML)
# ===========================================================================
class Logic:

    def calculate_carbon(self, org: float, nb: float) -> tuple:
        credits = (org * 0.5) + (nb * 1.0)
        revenue = credits * 1000
        lvl     = "🟢 High Potential" if credits > 5 else "🟡 Medium Potential"
        return lvl, credits, revenue

    def waste_revenue(self, w_type: str, qty: float) -> float:
        rates = {
            "Coconut Husks": 3.5, "Banana Stem":   2.0,
            "Paddy Straw":   1.5, "Rubber Wood":   8.0,
            "Arecanut Leaf": 2.5,
        }
        return qty * rates.get(w_type, 3.0)


db    = Database()
logic = Logic()


# ===========================================================================
# 7. SIDEBAR
# ===========================================================================
with st.sidebar:
    # ── Language Toggle (at the very top) ────────────────────────────────
    st.markdown("### 🌐 Language / ഭാഷ")
    current_lang = st.session_state.get("language", "English")
    
    col_en, col_ml = st.columns(2)
    with col_en:
        if st.button("English", use_container_width=True, 
                    type="primary" if current_lang == "English" else "secondary"):
            st.session_state.language = "English"
            st.rerun()
    with col_ml:
        if st.button("മലയാളം", use_container_width=True,
                    type="primary" if current_lang == "മലയാളം" else "secondary"):
            st.session_state.language = "മലയാളം"
            st.rerun()
    
    st.markdown("---")
    
    with st.expander(f"🔒 {t('admin_access')}"):
        admin_pass = st.text_input("Password", type="password", key="sidebar_admin_pass")
        if st.button("Login", key="sidebar_admin_btn"):
            correct = st.secrets.get("admin", {}).get("password", "")
            if correct and admin_pass == correct:
                st.session_state.admin_logged_in = True
                navigate_to("Admin Panel")
            else:
                st.error("Wrong Password")

    st.markdown("---")
    st.markdown(f"<h1>⚙️ {t('system_status')}</h1>", unsafe_allow_html=True)

    if st.session_state.system_unlocked:
        st.success(f"🟢 {t('farmer_active')}")
        st.markdown(f"**{t('user')}:** {st.session_state.get('farmer_name', 'Unknown')}")
    else:
        st.info(f"⚪ {t('system_ready')}")

    st.markdown("---")
    if st.button(f"🔴 {t('reset_app')}", type="primary"):
        fid = st.session_state.get("farmer_id")
        st.session_state.clear()
        st.session_state.farmer_id = fid
        st.rerun()

    # ── Live Weather Widget in Sidebar ───────────────────────
    st.markdown("---")
    st.markdown("<h1>🌦️ Live Weather</h1>", unsafe_allow_html=True)

    farmer_loc = st.session_state.get("farmer_loc", "Unknown")

    if WEATHER_API_KEY and farmer_loc not in ["Unknown", ""]:
        weather_data = get_weather(farmer_loc, WEATHER_API_KEY)
        if weather_data:
            emoji = weather_emoji(weather_data["condition"])
            st.markdown(
                f"**{emoji} {weather_data['location']}**\n\n"
                f"🌡️ {weather_data['temp']}°C &nbsp;&nbsp; "
                f"💧 {weather_data['humidity']}% humidity\n\n"
                f"🌬️ Wind: {weather_data['wind_speed']} km/h\n\n"
                f"*{weather_data['description'].capitalize()}*"
            )
        else:
            st.caption(f"⚠️ Could not fetch weather for '{farmer_loc}'")
    elif not WEATHER_API_KEY:
        st.caption("Add OpenWeatherMap API key to secrets.toml to enable weather.")
    else:
        st.caption("Save your profile first to see local weather.")


# ===========================================================================
# 8. ADMIN PANEL
# ===========================================================================
if st.session_state.current_page == "Admin Panel":
    if not st.session_state.admin_logged_in:
        st.error("⚠️ Unauthorized Access")
        st.stop()

    st.markdown("<h2>🔒 Admin Dashboard</h2>", unsafe_allow_html=True)
    st.markdown("### 🔍 Search & Filter Farmers")

    with st.form("filter_form"):
        c1, c2, c3 = st.columns(3)
        with c1: f_village = st.text_input("Village Name")
        with c2: f_name    = st.text_input("Farmer Name")
        with c3: f_land    = st.number_input("Min. Land Size (Acres)", 0.0)
        submitted = st.form_submit_button("🔎 Filter Data")

    with st.spinner("Loading data..."):
        df = db.fetch_filtered(f_village, f_name, f_land) if submitted else db.fetch_all()

    if df is not None and not df.empty:
        st.markdown("---")
        m1, m2 = st.columns(2)
        m1.metric("Records Found", len(df))
        try:    m2.metric("Total Land (Visible)", f"{df['land_size'].sum():.2f} Acres")
        except: pass
        st.dataframe(df, use_container_width=True)
        csv = df.to_csv(index=False).encode("utf-8")
        st.download_button("📥 Download Result (CSV)", csv, "farmers_data.csv", "text/csv")
    elif df is not None and df.empty:
        st.warning("No records found matching those filters.")

    st.markdown("---")
    if st.button("⬅️ Back to Home"):
        st.session_state.admin_logged_in = False
        navigate_to("Home")


# ===========================================================================
# 9. HOME PAGE
# ===========================================================================
elif st.session_state.current_page == "Home":
    st.markdown(f"""
<div style="background-color:#004D40;padding:40px;border-radius:20px;text-align:center;
            margin-bottom:30px;border:4px solid #00332A;box-shadow:0 4px 12px rgba(0,0,0,0.3);">
  <h1 style="color:#C8E6C9 !important;font-family:sans-serif;font-size:3.5rem;
             font-weight:900;margin:0;letter-spacing:1px;text-shadow:none;">
      {t('app_title')}
  </h1>
  <div style="color:#FFFFFF !important;font-size:1.4rem;font-weight:500;margin-top:15px;">
      {t('app_subtitle')}
  </div>
</div>
""", unsafe_allow_html=True)

    is_unlocked = st.session_state.system_unlocked
    col1, col2  = st.columns([1, 2], gap="large")

    with col1:
        st.info(f"👤 **{t('step1')}**")
        if st.button(f"👨🌾 {t('create_profile')}", use_container_width=True):
            navigate_to("Farmer Profile")

    with col2:
        if is_unlocked:
            st.success(f"🚀 **{t('step2')} ({t('ready')})**")
            c1, c2, c3, c4, c5 = st.columns(5)
            with c1:
                if st.button(f"💰 {t('price_prediction')}", use_container_width=True):
                    navigate_to("Price Prediction")
            with c2:
                if st.button(f"♻️ {t('waste_reuse')}", use_container_width=True):
                    navigate_to("Waste Reuse")
            with c3:
                if st.button(f"🌱 {t('carbon_credit')}", use_container_width=True):
                    navigate_to("Carbon Credit")
            with c4:
                if st.button(f"🌦️ {t('weather_advisor')}", use_container_width=True):
                    navigate_to("Weather")
            with c5:
                if st.button(f"📊 {t('summary_report')}", use_container_width=True):
                    navigate_to("Summary Report")
        else:
            st.warning(f"🔒 **{t('step2')} ({t('locked')})**")
            st.markdown(f"⚠️ **{t('unlock_msg')}**")
            c1, c2, c3, c4, c5 = st.columns(5)
            with c1: st.button(f"🔒 {t('price_prediction')}", disabled=True, use_container_width=True)
            with c2: st.button(f"🔒 {t('waste_reuse')}",      disabled=True, use_container_width=True)
            with c3: st.button(f"🔒 {t('carbon_credit')}",    disabled=True, use_container_width=True)
            with c4: st.button(f"🔒 {t('weather_advisor')}",  disabled=True, use_container_width=True)
            with c5: st.button(f"🔒 {t('summary_report')}",   disabled=True, use_container_width=True)


# ===========================================================================
# 10. FEATURE PAGES
# ===========================================================================

# ── FARMER PROFILE ──────────────────────────────────────────────────────────
elif st.session_state.current_page == "Farmer Profile":
    st.markdown("<h2>👨🌾 Create / Edit Farmer Profile</h2>", unsafe_allow_html=True)

    with st.form("profile"):
        c1, c2 = st.columns(2)
        name = c1.text_input(
            "Farmer Name",
            value=st.session_state.farmer_name if st.session_state.farmer_name != "Guest" else "",
        )
        loc  = c1.text_input(
            "Location / Village",
            value=st.session_state.farmer_loc if st.session_state.farmer_loc != "Unknown" else "",
        )
        land = c2.number_input("Total Land (Acres)", value=st.session_state.land_size,
                               min_value=0.1, step=0.1)

        if st.form_submit_button("💾 SAVE & UNLOCK SYSTEM"):
            if not name.strip():
                st.error("⚠️ Farmer name cannot be empty.")
            elif land <= 0:
                st.error("⚠️ Land size must be greater than 0 acres.")
            else:
                with st.spinner("Saving profile..."):
                    existing = db.farmer_exists(name.strip())
                    if existing:
                        db.update(existing["id"], name.strip(), loc.strip(), land)
                        st.session_state.farmer_id = existing["id"]
                        msg = "✅ Profile updated! Modules Unlocked."
                    else:
                        row = db.save(name.strip(), loc.strip(), land)
                        st.session_state.farmer_id = row["id"] if row else None
                        msg = "✅ Profile saved! Modules Unlocked."

                st.session_state.farmer_name     = name.strip()
                st.session_state.farmer_loc      = loc.strip()
                st.session_state.land_size       = land
                st.session_state.system_unlocked = True
                st.success(msg)

    if st.button("⬅️ Back"): navigate_to("Home")


# ── PRICE PREDICTION (ML-powered) ── ← THIS IS THE NEW VERSION
elif st.session_state.current_page == "Price Prediction":
    st.markdown("<h2>💰 AI Price Advisor</h2>", unsafe_allow_html=True)
    st.caption("🤖 Powered by Random Forest ML — trained on 5 years of Kerala crop price data")

    with st.form("price"):
        c1, c2 = st.columns(2)
        crop   = c1.selectbox("Select Crop", [
            "Coconut", "Rubber", "Black Pepper", "Banana (Nendran)",
            "Cardamom", "Tapioca", "Arecanut", "Rice", "Vegetables",
        ])
        market = c2.selectbox("Select Market", [
            "Local Mandi", "City Market", "Export Agent",
        ])

        if st.form_submit_button("🤖 Predict Price"):
            with st.spinner("Running ML model..."):
                result = price_model.predict(crop)

            # ── Main metrics ─────────────────────────────────────────────
            col_a, col_b = st.columns(2)
            col_a.metric(
                label=f"Predicted Price — {crop}",
                value=f"₹{result['price']:.2f} / kg",
                delta=result["trend"],
            )
            col_b.info(f"**📊 Market Insight:**\n\n{result['reason']}")

            st.caption(
                "ℹ️ This is an ML-based estimate using historical patterns. "
                "Always verify with your local mandi before selling."
            )

            # ── 7-Day Forecast Chart ─────────────────────────────────────
            st.markdown("**📈 7-Day Price Forecast**")
            fig, ax = plt.subplots(figsize=(9, 3))
            fig.patch.set_facecolor("white")
            ax.set_facecolor("#F9FBE7")

            days     = [f"Day {i+1}" for i in range(7)]
            forecast = result["forecast"]
            today_p  = result["price"]

            # Color each bar: green if higher than today, red if lower
            colors = []
            for p in forecast:
                if p > today_p * 1.01:   colors.append("#43A047")  # green
                elif p < today_p * 0.99: colors.append("#E53935")  # red
                else:                    colors.append("#FB8C00")  # orange

            ax.bar(days, forecast, color=colors, width=0.5, zorder=3)
            ax.axhline(today_p, color="#004D40", linestyle="--", linewidth=1.5,
                       label=f"Today ₹{today_p:.2f}", zorder=4)
            ax.legend(fontsize=9)
            ax.grid(axis="y", linestyle="--", alpha=0.4, color="gray", zorder=0)
            ax.tick_params(colors="black", labelcolor="black")
            ax.spines["bottom"].set_color("black")
            ax.spines["left"].set_color("black")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.set_ylabel("Price (₹/kg)", color="black", fontsize=10)
            ax.set_title(f"7-Day Forecast — {crop} ({market})", color="#004D40", fontsize=11)

            # Add price labels on each bar
            for i, val in enumerate(forecast):
                ax.text(i, val + max(forecast) * 0.01, f"₹{val:.0f}",
                        ha="center", va="bottom", fontsize=8, color="#212121")

            st.pyplot(fig)

            # ── Best day to sell ─────────────────────────────────────────
            st.markdown("**💡 Selling Recommendation**")
            price_range = max(forecast) - min(forecast)
            if price_range > today_p * 0.03:
                st.success(
                    f"✅ **Best day to sell: Day {result['best_day']}** "
                    f"(₹{max(forecast):.2f}/kg — "
                    f"₹{price_range:.2f} higher than the lowest forecast this week)"
                )
            else:
                st.info("ℹ️ Prices are stable this week. No major advantage to waiting.")

    if st.button("⬅️ Back"): navigate_to("Home")


# ── WASTE REUSE ─────────────────────────────────────────────────────────────
elif st.session_state.current_page == "Waste Reuse":
    st.markdown("<h2>♻️ Waste Intelligence</h2>", unsafe_allow_html=True)

    WASTE_INFO = {
        "Coconut Husks":  {"product": "Coir Fibre / Coir Pith",         "buyer": "Kerala Coir Board",      "process": "Retting & Defibring"},
        "Banana Stem":    {"product": "Banana Fibre / Organic Compost",  "buyer": "Textile Units / Co-ops", "process": "Fibre Extraction"},
        "Paddy Straw":    {"product": "Mushroom Cultivation / Biochar",  "buyer": "Agri Co-operatives",     "process": "Composting / Pyrolysis"},
        "Rubber Wood":    {"product": "Furniture / Plywood",             "buyer": "Timber Merchants",       "process": "Seasoning & Milling"},
        "Arecanut Leaf":  {"product": "Eco-friendly Plates / Packaging", "buyer": "Eco Product Exporters",  "process": "Washing & Pressing"},
    }

    with st.form("waste"):
        w_type = st.selectbox("Residue Type", list(WASTE_INFO.keys()))
        qty    = st.number_input("Quantity (kg)", min_value=1.0, value=100.0)

        if st.form_submit_button("Analyze"):
            info = WASTE_INFO[w_type]
            rev  = logic.waste_revenue(w_type, qty)
            st.success(f"✅ Recommended Product: **{info['product']}**")
            col1, col2, col3 = st.columns(3)
            col1.info(f"🏭 **Process**\n\n{info['process']}")
            col2.info(f"🛒 **Potential Buyer**\n\n{info['buyer']}")
            col3.metric("Estimated Revenue", f"₹{rev:,.2f}")
            st.caption(f"Rate: ₹{logic.waste_revenue(w_type, 1):.1f}/kg for {w_type}")

    if st.button("⬅️ Back"): navigate_to("Home")



# ── CARBON CREDIT ────────────────────────────────────────────────────────────
elif st.session_state.current_page == "Carbon Credit":
    st.markdown("<h2>🌱 Carbon Credit Module</h2>", unsafe_allow_html=True)

    # ── Constants (real ICM/VERRA 2024 rates) ────────────────────────────────
    RATE_PER_CREDIT = 950   # ₹ per tCO2e — ICM conservative mid-market rate
    ORGANIC_RATE    = 0.6   # tCO2e earned per organic acre per year
    NO_BURN_RATE    = 1.2   # tCO2e earned per no-burn acre per year
    total           = st.session_state.land_size

    # ── Progress bar showing which step the farmer is on ─────────────────────
    # We use session state to track which step is active
    if "carbon_step" not in st.session_state:
        st.session_state.carbon_step = 1

    step = st.session_state.carbon_step

    # Visual step indicator
    steps_labels = ["1️⃣ Land Details", "2️⃣ Eligibility Check", "3️⃣ Your Credits & Money", "4️⃣ How to Sell"]
    cols = st.columns(4)
    for i, (col, label) in enumerate(zip(cols, steps_labels)):
        if i + 1 == step:
            col.success(f"**{label}** ◀")
        elif i + 1 < step:
            col.info(label)
        else:
            col.markdown(f"<div style='color:#aaa'>{label}</div>", unsafe_allow_html=True)

    st.markdown("---")

    # ════════════════════════════════════════════════════════════════════════
    # STEP 1 — LAND DETAILS
    # ════════════════════════════════════════════════════════════════════════
    if step == 1:
        st.markdown("### 🌾 Step 1: Enter Your Land Details")
        st.markdown(
            f"Your total registered land is **{total} acres**. "
            "Tell us how much of it you use for organic farming and no-burn practice."
        )

        # ── KEY LOGIC EXPLANATION shown to farmer ────────────────────────
        st.info(
            "💡 **Important:** The same acre of land can qualify for BOTH "
            "organic farming AND no-burn credits at the same time. "
            "For example, if you have 2 acres where you do organic farming "
            "AND also don't burn — enter 2 in both boxes. "
            "They are independent practices, not separate land."
        )

        with st.form("step1_form"):
            c1, c2 = st.columns(2)

            org_acres = c1.number_input(
                "🌿 Organic Farming — How many acres?",
                min_value=0.0,
                max_value=float(total),
                step=0.1,
                value=0.0,
                help=(
                    "Acres where you grow crops WITHOUT chemical fertilizers "
                    "(urea, DAP) or chemical pesticides. "
                    "Only natural inputs like compost, cow dung, neem."
                )
            )

            nb_acres = c2.number_input(
                "🔥 No-Burn Practice — How many acres?",
                min_value=0.0,
                max_value=float(total),
                step=0.1,
                value=0.0,
                help=(
                    "Acres where you do NOT burn crop residue after harvest. "
                    "Can be the SAME acres as organic farming above."
                )
            )

            next1 = st.form_submit_button("Next → Eligibility Check")

        if next1:
            # ── Validation ────────────────────────────────────────────────
            if org_acres == 0 and nb_acres == 0:
                st.error(
                    "⚠️ You entered 0 for both. "
                    "You need at least some organic farming or no-burn acres "
                    "to earn carbon credits."
                )
            elif org_acres > total:
                st.error(
                    f"⚠️ Organic acres ({org_acres}) cannot exceed "
                    f"your total land ({total} acres)."
                )
            elif nb_acres > total:
                st.error(
                    f"⚠️ No-burn acres ({nb_acres}) cannot exceed "
                    f"your total land ({total} acres)."
                )
            else:
                # FIX 2: Each practice is checked against total independently
                # because the same acre CAN qualify for both practices
                st.session_state.carbon_org_acres = org_acres
                st.session_state.carbon_nb_acres  = nb_acres
                st.session_state.carbon_step      = 2
                st.rerun()

    # ════════════════════════════════════════════════════════════════════════
    # STEP 2 — ELIGIBILITY CHECK
    # ════════════════════════════════════════════════════════════════════════
    elif step == 2:
        org_acres = st.session_state.get("carbon_org_acres", 0)
        nb_acres  = st.session_state.get("carbon_nb_acres",  0)

        st.markdown("### ✅ Step 2: Eligibility Check")
        st.markdown(
            "Answer these simple questions honestly. "
            "These same questions will be asked by the carbon credit company "
            "during their verification visit. Your credits are calculated "
            "based on your answers."
        )

        with st.form("step2_form"):

            # FIX 1: Always define all variables with safe defaults first.
            # This prevents crashes when only one practice is entered.
            q1 = "Yes — I use chemical fertilizers"      # default = disqualified
            q2 = "Yes — I use chemical pesticides"       # default = disqualified
            q3 = "Less than 6 months"                    # default = disqualified
            q4 = "I burn them in the field"              # default = disqualified
            q5 = "Less than 6 months"                    # default = disqualified

            # ── Organic Farming Questions (only shown if org_acres > 0) ──
            if org_acres > 0:
                st.markdown(f"#### 🌿 About Your {org_acres} Organic Farming Acres")

                q1 = st.radio(
                    "Q1. Do you use chemical fertilizers like Urea or DAP on these acres?",
                    options=["Yes — I use chemical fertilizers",
                             "No — I only use natural inputs like compost or cow dung"],
                    index=0
                )

                q2 = st.radio(
                    "Q2. Do you use chemical pesticides or weedicides on these acres?",
                    options=["Yes — I use chemical pesticides",
                             "No — I use only natural methods like neem spray or hand weeding"],
                    index=0
                )

                q3 = st.selectbox(
                    "Q3. How long have you been doing organic farming on these acres?",
                    options=[
                        "Less than 6 months",
                        "6 months to 1 year",
                        "1 to 3 years",
                        "More than 3 years"
                    ]
                )
                st.markdown("")

            # ── No-Burn Questions (only shown if nb_acres > 0) ────────────
            if nb_acres > 0:
                st.markdown(f"#### 🔥 About Your {nb_acres} No-Burn Practice Acres")

                q4 = st.radio(
                    "Q4. After harvest, what do you do with leftover straw, stalks, or dry leaves?",
                    options=["I burn them in the field",
                             "I compost them or use as mulch",
                             "I leave them to decompose naturally",
                             "I sell them or give them to others"],
                    index=0
                )

                q5 = st.selectbox(
                    "Q5. How long have you been following no-burn practice?",
                    options=[
                        "Less than 6 months",
                        "6 months to 1 year",
                        "1 to 3 years",
                        "More than 3 years"
                    ]
                )
                st.markdown("")

            col_back, col_next = st.columns([1, 3])
            with col_back:
                go_back = st.form_submit_button("⬅️ Back")
            with col_next:
                next2 = st.form_submit_button("Next → Calculate My Credits")

        if go_back:
            st.session_state.carbon_step = 1
            st.rerun()

        if next2:
            # ── ELIGIBILITY LOGIC ─────────────────────────────────────────
            org_status = "none"
            nb_status  = "none"

            if org_acres > 0:
                uses_fert = q1.startswith("Yes")
                uses_pest = q2.startswith("Yes")

                if uses_fert or uses_pest:
                    org_status = "disqualified"
                elif q3 == "Less than 6 months":
                    org_status = "disqualified"
                elif q3 == "6 months to 1 year":
                    org_status = "half"
                elif q3 == "1 to 3 years":
                    org_status = "full"
                else:
                    org_status = "bonus"

            if nb_acres > 0:
                burns = q4.startswith("I burn")

                if burns:
                    nb_status = "disqualified"
                elif q5 == "Less than 6 months":
                    nb_status = "disqualified"
                elif q5 == "6 months to 1 year":
                    nb_status = "half"
                elif q5 == "1 to 3 years":
                    nb_status = "full"
                else:
                    nb_status = "bonus"

            # FIX 3: Calculate final credits HERE and save to session state
            # so Step 4 just reads it — no recalculation needed
            multiplier_map = {
                "disqualified": 0.0,
                "half":         0.5,
                "full":         1.0,
                "bonus":        1.2,
                "none":         0.0,
            }
            org_credits   = org_acres * ORGANIC_RATE * multiplier_map[org_status]
            nb_credits    = nb_acres  * NO_BURN_RATE  * multiplier_map[nb_status]
            total_credits = org_credits + nb_credits
            total_revenue = total_credits * RATE_PER_CREDIT

            st.session_state.carbon_org_status    = org_status
            st.session_state.carbon_nb_status     = nb_status
            st.session_state.carbon_org_credits   = org_credits    # saved here
            st.session_state.carbon_nb_credits    = nb_credits     # saved here
            st.session_state.carbon_total_credits = total_credits  # saved here
            st.session_state.carbon_total_revenue = total_revenue  # saved here
            st.session_state.carbon_step          = 3
            st.rerun()

    # ════════════════════════════════════════════════════════════════════════
    # STEP 3 — CREDITS & MONEY
    # Shows exactly how many credits the farmer earned and why
    # Logic: status → multiplier → credits → revenue
    # ════════════════════════════════════════════════════════════════════════
    elif step == 3:
        org_acres  = st.session_state.get("carbon_org_acres",  0)
        nb_acres   = st.session_state.get("carbon_nb_acres",   0)
        org_status = st.session_state.get("carbon_org_status", "none")
        nb_status  = st.session_state.get("carbon_nb_status",  "none")

        st.markdown("### 💰 Step 3: Your Carbon Credits & Earnings")

        # ── Status → Multiplier map ───────────────────────────────────────
        # This is the core logic that converts eligibility into credit amount
        multiplier_map = {
            "disqualified": 0.0,   # 0%   — failed eligibility
            "half":         0.5,   # 50%  — under 1 year practice
            "full":         1.0,   # 100% — 1-3 years practice
            "bonus":        1.2,   # 120% — 3+ years, committed farmer
            "none":         0.0,   # not entered
        }

        label_map = {
            "disqualified": "❌ Disqualified",
            "half":         "⚠️ 50% — Practice under 1 year",
            "full":         "✅ 100% — Fully Eligible",
            "bonus":        "🌟 120% — Bonus for 3+ Years",
            "none":         "—",
        }

        # ── Calculate credits ─────────────────────────────────────────────
        org_multiplier = multiplier_map[org_status]
        nb_multiplier  = multiplier_map[nb_status]

        org_credits = org_acres * ORGANIC_RATE * org_multiplier
        nb_credits  = nb_acres  * NO_BURN_RATE  * nb_multiplier
        total_credits = org_credits + nb_credits
        total_revenue = total_credits * RATE_PER_CREDIT
        max_credits   = total * ((ORGANIC_RATE + NO_BURN_RATE) / 2)
        max_revenue   = max_credits * RATE_PER_CREDIT

        # ── Eligibility summary ───────────────────────────────────────────
        st.markdown("#### 📋 Eligibility Result")

        result_rows = []
        if org_acres > 0:
            result_rows.append({
                "Practice":           "🌿 Organic Farming",
                "Acres Entered":      org_acres,
                "Eligibility Status": label_map[org_status],
                "Credit Multiplier":  f"{int(org_multiplier * 100)}%",
                "Credits Earned":     f"{org_credits:.2f} tCO2e",
                "Annual Revenue":     f"₹{org_credits * RATE_PER_CREDIT:,.0f}",
            })
        if nb_acres > 0:
            result_rows.append({
                "Practice":           "🔥 No-Burn Practice",
                "Acres Entered":      nb_acres,
                "Eligibility Status": label_map[nb_status],
                "Credit Multiplier":  f"{int(nb_multiplier * 100)}%",
                "Credits Earned":     f"{nb_credits:.2f} tCO2e",
                "Annual Revenue":     f"₹{nb_credits * RATE_PER_CREDIT:,.0f}",
            })

        st.dataframe(pd.DataFrame(result_rows), use_container_width=True, hide_index=True)

        st.markdown("---")

        if total_credits == 0:
            # ── Fully disqualified ────────────────────────────────────────
            st.error(
                "🚫 **Result: You do not qualify for carbon credits right now.**\n\n"
                "This is based on your answers above."
            )
            if org_status == "disqualified" and org_acres > 0:
                st.warning(
                    "**For Organic Farming:** You need to stop using chemical "
                    "fertilizers and pesticides completely, and maintain that "
                    "for at least 6 months before you become eligible."
                )
            if nb_status == "disqualified" and nb_acres > 0:
                st.warning(
                    "**For No-Burn Practice:** Stop burning crop residue and "
                    "start composting or mulching instead. Maintain this for "
                    "6 months to become eligible."
                )
            st.info(
                "💡 Come back after following these practices and your credits "
                "will be calculated then."
            )

        else:
            # ── Show results ──────────────────────────────────────────────
            lvl = "🟢 High Potential" if total_credits > 5 else "🟡 Medium Potential"

            m1, m2, m3 = st.columns(3)
            m1.metric("✅ Total Credits",     f"{total_credits:.2f} tCO2e/year", lvl)
            m2.metric("💰 Annual Revenue",    f"₹{total_revenue:,.0f}")
            m3.metric("📈 Market Rate Used",  f"₹{RATE_PER_CREDIT}/tCO2e", "ICM 2024")

            # ── Explain each status ───────────────────────────────────────
            if org_status == "half":
                st.warning(
                    "⚠️ Your organic farming credits are at **50%** because "
                    "you have been practising for less than 1 year. "
                    "Once you complete 1 full year, your credits will double automatically."
                )
            if nb_status == "half":
                st.warning(
                    "⚠️ Your no-burn credits are at **50%** because practice "
                    "is under 1 year. Complete 1 full year to get 100% credits."
                )
            if org_status == "bonus" or nb_status == "bonus":
                st.success(
                    "🌟 You earned a **20% bonus** for practising for more than "
                    "3 years. Long-term sustainable farmers get rewarded more!"
                )

            st.markdown("---")

            # ── Revenue vs potential bar chart ────────────────────────────
            st.markdown("**📊 Your Earnings vs Maximum Possible**")
            fig, ax = plt.subplots(figsize=(8, 3))
            fig.patch.set_facecolor("white")
            ax.set_facecolor("#F9FBE7")
            bar_vals   = [total_revenue, max_revenue]
            bar_labels = ["Your Verified\nEarnings", "Maximum\nPossible"]
            bar_colors = ["#43A047", "#E0E0E0"]
            bars = ax.bar(bar_labels, bar_vals, color=bar_colors, width=0.4)
            for bar, val in zip(bars, bar_vals):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + max_revenue * 0.02,
                    f"₹{val:,.0f}", ha="center",
                    fontsize=10, fontweight="bold", color="#212121"
                )
            ax.grid(axis="y", linestyle="--", alpha=0.4)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.set_ylabel("Annual Revenue (₹)", color="black")
            ax.tick_params(colors="black")
            st.pyplot(fig)

            # ── 5-year projection ─────────────────────────────────────────
            st.markdown("**📈 If You Continue — 5-Year Income Estimate**")
            st.caption("Carbon credit prices grow ~8% per year (ICM historical trend)")
            years   = [f"Year {i}" for i in range(1, 6)]
            yr_revs = [total_revenue * (1.08 ** i) for i in range(5)]
            fig2, ax2 = plt.subplots(figsize=(8, 2.5))
            fig2.patch.set_facecolor("white")
            ax2.set_facecolor("#F9FBE7")
            ax2.plot(years, yr_revs, color="#2E7D32", marker="o", linewidth=2.5)
            ax2.fill_between(years, yr_revs, alpha=0.15, color="#43A047")
            for i, val in enumerate(yr_revs):
                ax2.text(i, val + max(yr_revs) * 0.04,
                         f"₹{val:,.0f}", ha="center", fontsize=8, color="#1B5E20")
            ax2.grid(True, linestyle="--", alpha=0.4)
            ax2.spines["top"].set_visible(False)
            ax2.spines["right"].set_visible(False)
            ax2.set_ylabel("Revenue (₹)", color="black", fontsize=9)
            ax2.tick_params(colors="black")
            st.pyplot(fig2)

            # ── Improvement tip ───────────────────────────────────────────
            gap = max_revenue - total_revenue
            if gap > 0:
                st.info(
                    f"💡 **You are leaving ₹{gap:,.0f}/year on the table.** "
                    "You can earn this by converting more of your land to "
                    "organic farming or no-burn practice and maintaining it "
                    "for 1+ year."
                )

        # Navigation buttons
        st.markdown("---")
        col_back, col_next = st.columns([1, 3])
        with col_back:
            if st.button("⬅️ Back to Eligibility"):
                st.session_state.carbon_step = 2
                st.rerun()
        with col_next:
            if total_credits > 0:
                if st.button("Next → How to Sell My Credits →"):
                    st.session_state.carbon_step = 4
                    st.rerun()

    # ════════════════════════════════════════════════════════════════════════
    # STEP 4 — HOW TO SELL
    # Shows farmer exactly what to do next with their credits
    # ════════════════════════════════════════════════════════════════════════
    elif step == 4:
        total_credits = st.session_state.get("carbon_org_acres", 0) * ORGANIC_RATE \
                      * {"disqualified":0,"half":0.5,"full":1.0,"bonus":1.2,"none":0}.get(
                            st.session_state.get("carbon_org_status","none"), 0) \
                      + st.session_state.get("carbon_nb_acres", 0) * NO_BURN_RATE \
                      * {"disqualified":0,"half":0.5,"full":1.0,"bonus":1.2,"none":0}.get(
                            st.session_state.get("carbon_nb_status","none"), 0)
        total_revenue = total_credits * RATE_PER_CREDIT

        st.markdown("### 🚀 Step 4: How to Sell Your Credits")
        st.success(
            f"✅ You are eligible for **{total_credits:.2f} tCO2e credits** "
            f"worth approximately **₹{total_revenue:,.0f} per year**. "
            "Here is exactly what to do next."
        )

        st.markdown("---")

        with st.expander("📝 Action 1 — Collect These 4 Documents First", expanded=True):
            st.markdown(
                "Before contacting anyone, have these ready:\n\n"
                "1. **Land document** — Patta or Adangal (proves you own/lease the land)\n"
                "2. **Input purchase bills** — receipts showing you bought compost, "
                "bio-fertilizer, or organic inputs (not chemical ones)\n"
                "3. **Farm photos** — at least 5 photos of your farm with GPS location "
                "turned on when clicking\n"
                "4. **Bank account details** — for receiving payment directly"
            )

        with st.expander("📞 Action 2 — Contact One of These Organisations"):
            contact_df = pd.DataFrame([
                {
                    "Who to Contact":  "Kerala Krishi Bhavan (easiest for Kerala farmers)",
                    "What They Do":    "Government scheme — free registration, they guide you",
                    "How to Reach":    "Walk into your nearest Krishi Bhavan office",
                },
                {
                    "Who to Contact":  "EKI Energy Services (for faster payment)",
                    "What They Do":    "Private aggregator — handles all paperwork for you",
                    "How to Reach":    "ekienergy.com",
                },
                {
                    "Who to Contact":  "Join a Farmer Producer Organisation (FPO)",
                    "What They Do":    "Best for small farms — group credits get better rates",
                    "How to Reach":    "Ask at your Krishi Bhavan for nearest FPO",
                },
            ])
            st.dataframe(contact_df, use_container_width=True, hide_index=True)

        with st.expander("🔍 Action 3 — What Happens After You Register"):
            st.markdown(
                "1. **Verification visit** — A certified person visits your farm once a year "
                "to confirm your practices. This is **free** — the agency pays for it.\n\n"
                "2. **Credits issued** — After the visit, credits are issued in your name "
                "on the India Carbon Market (ICM) registry.\n\n"
                "3. **Payment** — The agency sells credits to companies and transfers "
                "money to your bank account within **30–60 days**.\n\n"
                "4. **Commission** — The agency takes 10–15% commission. "
                "You keep the rest."
            )

        with st.expander("⚠️ Important: What Not to Do"):
            st.markdown(
                "- **Do not pay anyone upfront** — legitimate carbon credit agencies "
                "never charge farmers registration fees\n"
                "- **Do not restart chemical farming** — if the verifier finds chemicals "
                "during the visit, all credits are cancelled\n"
                "- **Do not exaggerate your acres** — field measurement will be done "
                "during verification. Claim only what you actually practice."
            )

        st.markdown("---")
        if st.button("⬅️ Back to My Credits"):
            st.session_state.carbon_step = 3
            st.rerun()

    # ── Back to home button always visible ────────────────────────────────
    st.markdown("---")
    if st.button("🏠 Back to Home"):
        st.session_state.carbon_step = 1
        navigate_to("Home")

# ── WEATHER ADVISOR PAGE ────────────────────────────────────────────────────
elif st.session_state.current_page == "Weather":
    st.markdown("<h2>🌦️ Weather Advisor</h2>", unsafe_allow_html=True)

    farmer_loc = st.session_state.get("farmer_loc", "")

    # Allow manual location override
    col_loc, col_btn = st.columns([3, 1])
    with col_loc:
        search_loc = st.text_input(
            "Location",
            value=farmer_loc if farmer_loc not in ["Unknown", ""] else "",
            placeholder="Enter your village or city e.g. Kottayam",
        )
    with col_btn:
        st.markdown("<br>", unsafe_allow_html=True)
        search_clicked = st.button("🔍 Get Weather", use_container_width=True)

    # Use profile location if nothing typed
    location_to_use = search_loc.strip() if search_loc.strip() else farmer_loc

    if not WEATHER_API_KEY:
        # ── API key not set — show setup instructions ──────────────────
        st.warning("⚠️ OpenWeatherMap API key not configured.")
        st.markdown("""
**How to get a FREE API key (takes 2 minutes):**

1. Go to **https://openweathermap.org/api**
2. Click **"Sign Up"** — it's completely free
3. After signing in, go to **API Keys** tab
4. Copy your key

Then add this to your `.streamlit/secrets.toml` file:
```toml
[openweather]
api_key = "paste_your_key_here"
```
Then restart the app with `streamlit run app.py`
        """)

    elif not location_to_use or location_to_use == "Unknown":
        st.info("👆 Enter your village or city name above to get weather.")

    else:
        # ── Fetch and display weather ──────────────────────────────────
        with st.spinner(f"Fetching weather for {location_to_use}..."):
            weather = get_weather(location_to_use, WEATHER_API_KEY)

        if weather is None:
            st.error(
                f"❌ Could not find weather for **'{location_to_use}'**.\n\n"
                "Try a nearby larger city — e.g. instead of a small village, "
                "try 'Kottayam', 'Thrissur', 'Kozhikode', 'Thiruvananthapuram'."
            )
        else:
            emoji = weather_emoji(weather["condition"])

            # ── Current conditions cards ──────────────────────────────
            st.markdown(f"### {emoji} Current Weather — {weather['location']}")
            st.caption(f"As of {datetime.now().strftime('%d %b %Y, %I:%M %p')}")

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("🌡️ Temperature",  f"{weather['temp']}°C",
                      f"Feels like {weather['feels_like']}°C")
            m2.metric("💧 Humidity",     f"{weather['humidity']}%")
            m3.metric("🌬️ Wind Speed",   f"{weather['wind_speed']} km/h")
            m4.metric("👁️ Visibility",   f"{weather['visibility']} km")

            st.info(
                f"**Condition:** {emoji} {weather['description'].capitalize()}"
            )

            st.markdown("---")

            # ── Crop-specific farming advice ──────────────────────────
            st.markdown("### 🌾 Today's Farming Advice")
            st.caption("Based on current weather conditions for your crops")

            advice_list = get_farm_advice(weather, location_to_use)

            for advice in advice_list:
                if advice["level"] == "warning":
                    st.warning(f"{advice['icon']} {advice['message']}")
                elif advice["level"] == "success":
                    st.success(f"{advice['icon']} {advice['message']}")
                else:
                    st.info(f"{advice['icon']} {advice['message']}")

            st.markdown("---")

            # ── Kerala crop calendar context ──────────────────────────
            st.markdown("### 📅 Kerala Seasonal Context")
            month = datetime.now().month

            if month in [6, 7, 8, 9]:
                st.warning(
                    "🌧️ **Southwest Monsoon Season (June–September)**\n\n"
                    "Rubber tapping is difficult. Focus on transplanting, "
                    "land preparation, and organic farming activities. "
                    "Good time for Tapioca and Banana cultivation."
                )
            elif month in [10, 11]:
                st.info(
                    "🌦️ **Northeast Monsoon Season (October–November)**\n\n"
                    "Secondary rain season in Kerala. Black Pepper and Cardamom "
                    "harvest begins. Watch for fungal diseases in humid conditions."
                )
            elif month in [12, 1]:
                st.success(
                    "☀️ **Winter Season (December–January)**\n\n"
                    "Best season for Rubber tapping — dry weather gives maximum "
                    "latex yield. Sabarimala season drives Coconut demand up. "
                    "Ideal time for harvesting Black Pepper."
                )
            elif month in [2, 3, 4, 5]:
                st.success(
                    "☀️ **Summer / Pre-Monsoon (February–May)**\n\n"
                    "Peak Rubber tapping season. Ensure adequate irrigation for "
                    "Cardamom and Vegetables. Good time for Coconut harvesting "
                    "before monsoon begins."
                )

    if st.button("⬅️ Back"): navigate_to("Home")


# ── SUMMARY REPORT ───────────────────────────────────────────────────────────
elif st.session_state.current_page == "Summary Report":
    st.markdown("<h2>📊 Farmer Summary Dashboard</h2>", unsafe_allow_html=True)

    name         = st.session_state.get("farmer_name", "N/A")
    loc          = st.session_state.get("farmer_loc",  "N/A")
    land         = st.session_state.land_size
    est_credits  = land * 1.5
    est_revenue  = est_credits * 950  # using real ICM rate
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # ── Key Metrics Cards ─────────────────────────────────────────────────
    st.markdown("### 📋 Profile Overview")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("👨‍🌾 Farmer", name)
    m2.metric("📍 Location", loc)
    m3.metric("🌾 Total Land", f"{land} Acres")
    m4.metric("✅ Status", "Active")

    st.markdown("---")

    # ── Visual Charts Section ─────────────────────────────────────────────
    st.markdown("### 📊 Carbon Credit Potential Analysis")

    chart_col1, chart_col2 = st.columns(2)

    # Chart 1: Land Allocation Pie Chart
    with chart_col1:
        st.markdown("**Land Usage Breakdown**")
        
        # Simulate realistic allocation for display
        organic_potential = land * 0.6  # 60% could be organic
        noburn_potential  = land * 0.8  # 80% could be no-burn
        overlap           = land * 0.5  # 50% overlap typical
        
        fig1, ax1 = plt.subplots(figsize=(6, 4))
        fig1.patch.set_facecolor("white")
        
        labels = ['Organic\nPotential', 'No-Burn\nPotential', 'Conventional']
        sizes  = [organic_potential, noburn_potential - overlap, land - organic_potential]
        colors = ['#66BB6A', '#FFA726', '#BDBDBD']
        explode = (0.05, 0.05, 0)
        
        ax1.pie(sizes, explode=explode, labels=labels, colors=colors,
                autopct='%1.1f%%', startangle=90, textprops={'fontsize': 9})
        ax1.axis('equal')
        st.pyplot(fig1)
        
        st.caption("Based on typical Kerala farm practices")

    # Chart 2: Revenue Projection Bar Chart
    with chart_col2:
        st.markdown("**Annual Revenue Potential**")
        
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        fig2.patch.set_facecolor("white")
        ax2.set_facecolor("#F9FBE7")
        
        scenarios = ['Current\nBaseline', 'With Organic\nFarming', 'With No-Burn', 'Both\nPractices']
        revenues  = [
            0,                              # baseline
            organic_potential * 0.6 * 950,  # organic only
            noburn_potential * 1.2 * 950,   # no-burn only
            est_revenue                     # both
        ]
        
        bars = ax2.bar(scenarios, revenues, color=['#E0E0E0', '#81C784', '#FFB74D', '#66BB6A'], width=0.6)
        
        # Add value labels on bars
        for bar, val in zip(bars, revenues):
            if val > 0:
                ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(revenues)*0.02,
                        f'₹{val:,.0f}', ha='center', fontsize=9, fontweight='bold')
        
        ax2.set_ylabel('Annual Revenue (₹)', fontsize=10)
        ax2.set_title('Carbon Credit Income Scenarios', fontsize=11, pad=15)
        ax2.grid(axis='y', linestyle='--', alpha=0.3)
        ax2.spines['top'].set_visible(False)
        ax2.spines['right'].set_visible(False)
        ax2.tick_params(labelsize=8)
        
        st.pyplot(fig2)
        
        st.caption("ICM 2024 rate: ₹950/tCO2e")

    st.markdown("---")

    # ── Estimated Credits Breakdown ──────────────────────────────────────
    st.markdown("### 💰 Financial Summary")
    
    summary_col1, summary_col2 = st.columns(2)
    
    with summary_col1:
        st.info(
            f"**Estimated Annual Carbon Credits**\n\n"
            f"🌱 Organic Farming: {organic_potential * 0.6:.2f} tCO2e\n\n"
            f"🔥 No-Burn Practice: {noburn_potential * 1.2:.2f} tCO2e\n\n"
            f"**Total Potential: {est_credits:.2f} tCO2e/year**"
        )
    
    with summary_col2:
        st.success(
            f"**Estimated Annual Revenue**\n\n"
            f"💵 At current market rate (₹950/tCO2e):\n\n"
            f"**₹ {est_revenue:,.0f} per year**\n\n"
            f"Payment frequency: Annually after verification"
        )

    # ── 5-Year Projection Line Chart ─────────────────────────────────────
    st.markdown("---")
    st.markdown("### 📈 5-Year Income Projection")
    st.caption("Assuming 8% annual carbon price growth (ICM historical trend)")
    
    fig3, ax3 = plt.subplots(figsize=(10, 4))
    fig3.patch.set_facecolor("white")
    ax3.set_facecolor("#F9FBE7")
    
    years = ['Year 1', 'Year 2', 'Year 3', 'Year 4', 'Year 5']
    proj_revenue = [est_revenue * (1.08 ** i) for i in range(5)]
    cumulative   = [sum(proj_revenue[:i+1]) for i in range(5)]
    
    ax3.plot(years, proj_revenue, marker='o', linewidth=2.5, markersize=8, 
             color='#2E7D32', label='Annual Income')
    ax3.plot(years, cumulative, marker='s', linewidth=2.5, markersize=7, 
             color='#1565C0', linestyle='--', label='Cumulative Total')
    
    # Add value labels
    for i, (y, val) in enumerate(zip(years, proj_revenue)):
        ax3.text(i, val + max(proj_revenue)*0.03, f'₹{val:,.0f}', 
                ha='center', fontsize=8, color='#1B5E20')
    
    ax3.set_ylabel('Revenue (₹)', fontsize=10)
    ax3.set_title('Carbon Credit Income - 5 Year Outlook', fontsize=12, pad=15)
    ax3.legend(loc='upper left', fontsize=9)
    ax3.grid(True, linestyle='--', alpha=0.4)
    ax3.spines['top'].set_visible(False)
    ax3.spines['right'].set_visible(False)
    
    st.pyplot(fig3)
    
    st.info(
        f"💡 **Total 5-Year Earnings Potential: ₹{cumulative[-1]:,.0f}**\n\n"
        "This projection assumes you maintain organic farming and no-burn practices "
        "for the full 5 years and complete annual verification."
    )

    st.markdown("---")

    # ── Download Report Button ───────────────────────────────────────────
    st.markdown("### 📥 Download Report")
    
    report_df = pd.DataFrame([{
        "Report Generated":                generated_at,
        "Farmer Name":                     name,
        "Location":                        loc,
        "Total Land (Acres)":              land,
        "Organic Potential (Acres)":       round(organic_potential, 2),
        "No-Burn Potential (Acres)":       round(noburn_potential, 2),
        "Est. Credits (tCO2e/yr)":         round(est_credits, 2),
        "Est. Annual Revenue (₹)":         round(est_revenue, 0),
        "5-Year Total Revenue (₹)":        round(cumulative[-1], 0),
        "Profile Status":                  "Active",
        "Carbon Monitoring":               "Enabled",
        "Market Rate Used":                "₹950/tCO2e (ICM 2024)",
    }])
    
    csv_report = report_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="📥 Download Full Report (CSV)",
        data=csv_report,
        file_name=f"AgroCarbon_Dashboard_{name}_{datetime.now().strftime('%Y%m%d')}.csv",
        mime="text/csv",
        use_container_width=True,
    )

    if st.button("⬅️ Back to Home"): navigate_to("Home")
