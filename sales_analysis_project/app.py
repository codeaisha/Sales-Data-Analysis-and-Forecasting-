import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from prophet import Prophet
import numpy as np

st.set_page_config(
    page_title="Sales Analysis & Forecasting",
    layout="wide",
    page_icon="icons/title.png"
)


st.markdown("""
<style>
/* ---------- Base / Page ---------- */
:root{
  --violet-600: #7C3AED;
  --violet-500: #8B5CF6;
  --violet-400: #9F7CFF;
  --soft-bg: #F7F8FB;
  --card-bg: rgba(255,255,255,0.95);
  --glass-border: rgba(140, 116, 255, 0.18);
  --sidebar-accent: rgba(139,92,246,0.12);
}

/* page background + subtle dimming of the image for clarity */
[data-testid="stAppViewContainer"]{
  background-color: var(--soft-bg);
  background-image: linear-gradient(rgba(247,248,251,0.93), rgba(247,248,251,0.93)),
                    url("https://images.unsplash.com/photo-1556761175-5973dc0f32e7?auto=format&fit=crop&w=1950&q=80");
  background-size: cover;
  background-position: center;
}

/* make block container content feel like cards */
.block-container {
  background: linear-gradient(180deg, rgba(255,255,255,0.96), rgba(250,250,253,0.98));
  border-radius: 16px;
  padding: 26px;
  margin-bottom: 20px;

  /* new: layered shadow + soft outline to boost visibility */
  box-shadow:
    0 18px 50px rgba(40,24,90,0.08),
    0 6px 18px rgba(92,62,180,0.06),
    inset 0 1px 0 rgba(255,255,255,0.6);

  border: 1px solid rgba(140,116,255,0.08);
  position: relative;
  transition: transform .12s ease, box-shadow .18s ease;
}

/* subtle lift on hover (desktop) so it feels interactive */
.block-container:hover {
  transform: translateY(-6px);
  box-shadow:
    0 28px 80px rgba(40,24,90,0.10),
    0 8px 28px rgba(92,62,180,0.08),
    inset 0 1px 0 rgba(255,255,255,0.7);
}

/* decorative gradient strip on left side of card for emphasis */
.block-container::before{
  content: none;
  position: absolute;
  left: 14px;
  top: 14px;
  bottom: 14px;
  width: 6px;
  border-radius: 6px;
  background: linear-gradient(180deg, var(--violet-500), var(--violet-400));
  box-shadow: 0 8px 20px rgba(139,92,246,0.08);
}

/* ---------- Typography ---------- */
body, .css-1v3fvcr, .stText {
  font-family: "Poppins", system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial;
  color: #1f2430;
}

/* main header styles */
.main-title {
  font-size: 40px;
  font-weight: 800;
  color: var(--violet-600);
  margin: 0 0 4px 0;
}
.sub-title {
  font-size: 15.5px;
  color: #505463;
  margin-bottom: 22px;
  font-weight: 600;
}

/* decorative thin line above heading */
.header-hr {
  height: 3px;
  width: 160px;
  background: linear-gradient(90deg, rgba(108,99,255,0.95), rgba(159,124,255,0.85));
  border-radius: 6px;
  margin: 14px auto 12px auto;
  box-shadow: 0 6px 18px rgba(108,99,255,0.08);
}

.header-container {
  text-align: center;
  margin-bottom: 6px;
}

/* ---------- Sidebar (Glass + soft violet tint) ---------- */
section[data-testid="stSidebar"] {
  background: linear-gradient(
      to bottom,
      rgba(255,255,255,0.06),
      rgba(255,255,255,0.03)
    );
  backdrop-filter: blur(10px) saturate(120%);
  -webkit-backdrop-filter: blur(10px) saturate(120%);
  border-right: 1px solid var(--glass-border);
  padding-top: 22px;
}

/* sidebar content wrapper for spacing */
section[data-testid="stSidebar"] .css-1d391kg {
  padding-left: 22px;
  padding-right: 16px;
}

/* upload tile title - made into a visible pill with violet tint */
section[data-testid="stSidebar"] .menu-text {
  color: #ffffff !important;
  font-weight: 900 !important;
  font-size: 15.5px !important;
  display: inline-flex;
  align-items: center;
  gap: 10px;
  background: linear-gradient(90deg, rgba(139,92,246,0.95), rgba(108,99,255,0.95));
  padding: 8px 12px;
  border-radius: 12px;
  box-shadow: 0 8px 26px rgba(99, 61, 207, 0.12);
}

/* ensure uploader control contrast: stronger border + subtle bg */
section[data-testid="stSidebar"] .stFileUploader {
  background: rgba(255,255,255,0.03);
  border-radius: 12px;
  padding: 10px;
  border: 1px solid rgba(255,255,255,0.06);
  box-shadow: 0 6px 16px rgba(20,12,40,0.03);
}

/* nav labels — target the labels inside radio group */
section[data-testid="stSidebar"] div[role="radiogroup"] > label {
  color: #ffffff !important;
  font-weight: 800;
  font-size: 15.5px;
  background: transparent;
  border-radius: 10px;
  padding: 8px 10px;
  display: flex;
  align-items: center;
  gap: 10px;
}

/* hovered nav */
section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
  background: linear-gradient(90deg, rgba(140,116,255,0.12), rgba(108,99,255,0.06)) !important;
  cursor: pointer;
}

/* selected radio — stronger subtle highlight */
section[data-testid="stSidebar"] div[role="radiogroup"] > label[data-selected="true"] {
  background: linear-gradient(90deg, rgba(139,92,246,0.18), rgba(108,99,255,0.09)) !important;
  color: #0f1224 !important;
  font-weight: 900;
  box-shadow: 0 6px 18px rgba(108,99,255,0.10);
}

/* make radio circle more visible */
section[data-testid="stSidebar"] div[role="radiogroup"] > label input[type="radio"]{
  accent-color: var(--violet-500);
}

/* ---------- Buttons ---------- */
div.stButton > button:first-child {
  background: linear-gradient(90deg, var(--violet-500), var(--violet-400));
  color: #fff;
  font-weight: 800;
  border-radius: 10px;
  padding: 8px 14px;
  border: none;
  box-shadow: 0 8px 22px rgba(139,92,246,0.12);
  transition: transform .12s ease, box-shadow .12s ease;
}
div.stButton > button:first-child:hover {
  transform: translateY(-3px);
  box-shadow: 0 12px 36px rgba(139,92,246,0.18);
}

/* ---------- DataFrame / charts container ---------- */
.stDataFrame, .element-container:has(.stPyplot) {
  border-radius: 10px !important;
  overflow: hidden;
  background: white !important;
  padding: 8px;
  box-shadow: 0 6px 20px rgba(37, 36, 70, 0.04);
}

/* make table text readable */
.stDataFrame table {
  color: #111827 !important;
}

/* chart title default */
h3 {
  color: #2b2b35;
  font-weight: 700;
}

/* download card */
.download-card {
  background: linear-gradient(135deg, rgba(247,245,255,0.9), rgba(237,232,255,0.95));
  padding: 12px;
  border-radius: 10px;
  border: 1px solid rgba(139,92,246,0.08);
  margin-top: 12px;
}

/* hide default footer */
footer { visibility: hidden; }

/* scrollbar tint */
::-webkit-scrollbar { width: 8px; height: 8px; }
::-webkit-scrollbar-thumb {
  background: rgba(139,92,246,0.25);
  border-radius: 10px;
}
::-webkit-scrollbar-track { background: rgba(255,255,255,0.0); }

/* Responsive tweaks for narrower widths */
@media (max-width: 900px) {
  .main-title { font-size: 28px; }
  .block-container { padding: 14px; }
  section[data-testid="stSidebar"] .css-1d391kg { padding-left: 12px; padding-right: 12px; }
}
</style>
""", unsafe_allow_html=True)

#header_container
st.markdown("""
<div class="header-container">
  <div class="header-hr"></div>
  <h1 class='main-title'>Sales Data Analysis & Forecasting</h1>
  <p class='sub-title'>Automatic insights, trends, and easy-to-understand forecasting</p>
</div>
""", unsafe_allow_html=True)



st.sidebar.markdown("<div class='menu-text'>📂 Upload Data</div>", unsafe_allow_html=True)
uploaded_file = st.sidebar.file_uploader("Upload CSV or Excel file", type=["csv", "xlsx"])


menu = st.sidebar.radio("Navigate", ["🏠 Home", "📊 Overview", "📈 Forecast", "💡 Insights", "📄 Reports"])

#loading_dataset
df = None
if uploaded_file:
    try:
        if uploaded_file.name.endswith(".csv"):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)
    except Exception as e:
        st.error(f"Error loading file: {e}")

#home_page
if menu == "🏠 Home":
    st.markdown("""
<div class="block-container" style="display:block;">
    <h2 style="margin:0 0 8px 0; color:#6C63FF; font-weight:800;">Welcome to the Sales Data Analysis Dashboard</h2>
    <div style="margin-top:10px; color:#3b3b46; font-weight:600; line-height:1.8;">
        <div>⏺ Upload once — works across all pages</div>
        <div>⏺ Automatic dataset summary</div>
        <div>⏺ Smart correlation & trend charts</div>
        <div>⏺ Prophet-based forecasting</div>
        <div>⏺ Instant insights by month & product</div>
        <div>⏺ Downloadable reports</div>
    </div>
</div>
""", unsafe_allow_html=True)


    if not uploaded_file:
        st.info("👉 Upload your dataset from the sidebar to begin.")

#overview_bar
elif menu == "📊 Overview":
    if df is not None:
        st.markdown("<div class='block-container'>", unsafe_allow_html=True)

        # ---- Detect important columns automatically ----
        date_col = next((c for c in df.columns if "date" in c.lower()), None)
        sales_col = next((c for c in df.columns if "sales" in c.lower()), None)
        product_col = next((c for c in df.columns if "product" in c.lower()), None)
        region_col = next((c for c in df.columns if "region" in c.lower() or "country" in c.lower()), None)

        # ---- Ensure correct date parsing ----
        if date_col:
            df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
            df = df.dropna(subset=[date_col])

        # ---- KPI Summary Cards ----
        st.markdown("### 📈 Key Performance Indicators")

        if sales_col and date_col:
            total_sales = df[sales_col].sum()
            avg_sales = df[sales_col].mean()
            monthly_sales = df.groupby(df[date_col].dt.to_period('M'))[sales_col].sum()
            best_month = str(monthly_sales.idxmax())
            worst_month = str(monthly_sales.idxmin())

            col1, col2, col3, col4 = st.columns(4)
            col1.metric("💰 Total Sales", f"{total_sales:,.0f}")
            col2.metric("📅 Average Monthly Sales", f"{avg_sales:,.0f}")
            col3.metric("🏆 Best Month", best_month)
            col4.metric("📉 Lowest Month", worst_month)
        else:
            st.warning("⚠ Please ensure your dataset has Date and Sales columns.")

        st.markdown("---")

        # ---- Universal Power BI Style Filter ----
        st.markdown("### 🎛️ Interactive Data Filter (Power BI Style)")

        # Detect categorical columns (non-numeric)
        categorical_cols = df.select_dtypes(exclude=np.number).columns.tolist()

        if categorical_cols:
            selected_col = st.selectbox("Select column to filter by:", categorical_cols)
            all_values = sorted(df[selected_col].dropna().unique())
            selected_values = st.multiselect(
                f"Select {selected_col} values to include:",
                options=all_values,
                default=all_values
            )

            if selected_values:
                df = df[df[selected_col].isin(selected_values)]
            else:
                st.warning("No values selected — showing empty results.")
                df = df.iloc[0:0]
        else:
            st.info("No categorical columns available for filtering.")

        # ---- Trend Chart ----
        if date_col and sales_col:
            st.markdown("### 📊 Sales Trend Over Time")
            df_sorted = df.sort_values(by=date_col)
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.plot(df_sorted[date_col], df_sorted[sales_col], color="#7C3AED", linewidth=2)
            ax.fill_between(df_sorted[date_col], df_sorted[sales_col], color="#E9D8FF", alpha=0.5)
            ax.set_title("Sales Trend Over Time", fontsize=13)
            ax.set_xlabel("Date")
            ax.set_ylabel("Sales")
            st.pyplot(fig)


        # ---- Top Products ----
        if product_col and sales_col:
            st.markdown("### 🏆 Top 5 Products by Sales")
            top_products = df.groupby(product_col)[sales_col].sum().sort_values(ascending=False).head(5)

            fig, ax = plt.subplots(figsize=(8, 4))
            bars = ax.barh(
                top_products.index,
                top_products.values,
                color=["#C4B5FD", "#A78BFA", "#8B5CF6", "#7C3AED", "#6D28D9"],
                edgecolor="none"
            )

            # Add value labels on bars
            for bar in bars:
                ax.text(
                    bar.get_width() + 0.01 * max(top_products.values),
                    bar.get_y() + bar.get_height()/2,
                    f"{bar.get_width():,.0f}",
                    va="center",
                    fontsize=10,
                    color="#4B0082"
                )

            ax.set_xlabel("Total Sales", fontsize=11)
            ax.set_ylabel("")
            ax.set_title("Top 5 Products by Sales", fontsize=13, fontweight="bold")
            ax.grid(axis='x', linestyle='--', alpha=0.3)
            sns.despine(left=True, bottom=True)
            st.pyplot(fig)


        # ---- Region-wise Analysis ----
        if region_col and sales_col:
            st.markdown("### 🌍 Sales by Region")
            region_sales = df.groupby(region_col)[sales_col].sum().sort_values(ascending=False)

            fig, ax = plt.subplots(figsize=(8, 4))
            bars = ax.bar(
                region_sales.index,
                region_sales.values,
                color="#A78BFA",
                edgecolor="none"
            )

            # Add value labels
            for bar in bars:
                ax.text(
                    bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 0.01 * max(region_sales.values),
                    f"{bar.get_height():,.0f}",
                    ha="center",
                    fontsize=10,
                    color="#4B0082"
                )

            ax.set_xlabel("")
            ax.set_ylabel("Total Sales", fontsize=11)
            ax.set_title("Sales by Region", fontsize=13, fontweight="bold")
            plt.xticks(rotation=20, ha='right')
            ax.grid(axis='y', linestyle='--', alpha=0.3)
            sns.despine(left=True, bottom=True)
            st.pyplot(fig)


        # ---- Correlation Heatmap ----
        num_cols = df.select_dtypes(include=np.number).columns
        if len(num_cols) > 1:
            st.markdown("### 🔍 Correlation Heatmap")
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.heatmap(df[num_cols].corr(), annot=True, cmap="Purples", ax=ax)
            st.pyplot(fig)

        st.markdown("</div>", unsafe_allow_html=True)

    else:
        st.warning("Please upload a dataset first.")

#forecast_page
elif menu == "📈 Forecast":
    if df is not None:
        # --- Step 1: Detect Date column automatically ---
        date_col = next((c for c in df.columns if "date" in c.lower()), None)

        # --- Step 2: Power BI Style - Select value column manually ---
        st.markdown("<div class='block-container'><h3 style='margin-bottom:6px;color:#5b2fd7;'>📈 Smart Forecast (Power BI Style)</h3>", unsafe_allow_html=True)
        value_col = st.selectbox("💰 Select Value Column for Forecasting", [c for c in df.columns if df[c].dtype != 'object'])

        # --- Step 3: Optional Category filter (like Power BI slicer) ---
        cat_cols = [c for c in df.columns if df[c].nunique() < 25 and c not in [date_col, value_col]]
        selected_cat = st.selectbox("🎯 Select Category Column (Optional)", ["None"] + cat_cols)

        if selected_cat != "None":
            selected_items = st.multiselect("Select items to include in forecast", df[selected_cat].unique())
            if selected_items:
                df = df[df[selected_cat].isin(selected_items)]

        if date_col and value_col:
            # --- Step 4: Forecast duration slider ---
            st.markdown("### 🔮 Choose Forecast Period")
            forecast_months = st.slider(
                "Select how many months ahead you want to forecast:",
                min_value=1, max_value=12, value=3,
                help="Select number of months for future forecasting."
            )

            forecast_days = forecast_months * 30

            # --- Step 5: Prepare data ---
            df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
            df = df.dropna(subset=[date_col, value_col])
            forecast_df = df[[date_col, value_col]].rename(columns={date_col: "ds", value_col: "y"})

            # --- Step 6: Train Prophet model ---
            model = Prophet()
            model.fit(forecast_df)

            # --- Step 7: Predict ---
            future = model.make_future_dataframe(periods=forecast_days)
            forecast = model.predict(future)

            # --- Step 8: Visualization ---
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.scatter(forecast_df["ds"], forecast_df["y"], label="Actual", color="#6C63FF", s=35, alpha=0.8)
            ax.plot(forecast["ds"], forecast["yhat"], label="Forecast", color="#FF6F91", linewidth=2)
            ax.fill_between(forecast["ds"], forecast["yhat_lower"], forecast["yhat_upper"],
                            color="#E9D8FF", alpha=0.5, label="Confidence Range")

            ax.set_title(f"{value_col} Forecast for Next {forecast_months} Month(s)", fontsize=13, color="#5B2FD7")
            ax.set_xlabel("Date", fontsize=10)
            ax.set_ylabel(value_col, fontsize=10)
            ax.legend(frameon=False)
            ax.grid(alpha=0.3)
            st.pyplot(fig)

            # --- Step 9: Forecast Summary ---
            avg_forecast = forecast.tail(forecast_days)["yhat"].mean()
            last_actual = forecast_df["y"].iloc[-1]

            st.markdown(
                f"""
                <div style='background-color:#f5f3ff;border-radius:10px;padding:15px;margin-top:10px;'>
                <h4 style='color:#5B2FD7;margin-bottom:6px;'>📊 Forecast Summary</h4>
                <ul style='color:#444;'>
                    <li><b>Forecast Period:</b> {forecast_months} month(s)</li>
                    <li><b>Predicted Average {value_col}:</b> {avg_forecast:.2f}</li>
                    <li><b>Last Actual {value_col}:</b> {last_actual:.2f}</li>
                </ul>
                </div>
                """,
                unsafe_allow_html=True
            )

            # --- Step 10: Explanation ---
            with st.expander("🧠 How this Forecast Works"):
                st.markdown(f"""
                - You can now **select any numeric column** for forecasting (not just sales).
                - You can also **filter by category** (e.g., product, region) like Power BI slicers.
                - Forecasting uses **Prophet**, which models seasonality and trends.
                - Visualization includes:
                    - **Purple Line** → Actual values  
                    - **Pink Line** → Forecast  
                    - **Light Violet Band** → Confidence interval  
                """)
        else:
            st.warning("⚠ Please ensure your dataset has a Date and numeric value column.")
    else:
        st.warning("Please upload your dataset first.")


#insights_page
elif menu == "💡 Insights":
    if df is not None:
        st.markdown("<div class='block-container'><h3 style='margin-bottom:6px;color:#5b2fd7;'>Quick Insights</h3>", unsafe_allow_html=True)

        date_col = next((c for c in df.columns if "date" in c.lower()), None)
        sales_col = next((c for c in df.columns if "sales" in c.lower()), None)

        if date_col and sales_col:
            df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
            df = df.dropna(subset=[date_col])
            monthly = df.groupby(df[date_col].dt.to_period('M'))[sales_col].sum()

            st.write("📈 *Best Month:*", monthly.idxmax(), f"→ {monthly.max():,.0f}")
            st.write("📉 *Lowest Month:*", monthly.idxmin(), f"→ {monthly.min():,.0f}")

            fig, ax = plt.subplots(figsize=(8, 4))
            monthly.plot(kind='bar', ax=ax, color='#9F7CFF')
            ax.set_title("Monthly Sales Overview")
            st.pyplot(fig)

            st.markdown("</div>", unsafe_allow_html=True)
        else:
            st.warning("No valid Date/Sales columns for insights.")
    else:
        st.warning("Please upload your dataset first.")

#reports_page
elif menu == "📄 Reports":
    if df is not None:
        st.markdown("<div class='block-container'><h3 style='margin-bottom:6px;color:#5b2fd7;'>Export Reports</h3>", unsafe_allow_html=True)
        csv = df.to_csv(index=False).encode('utf-8')
        st.download_button("⬇ Download Original Dataset (CSV)", data=csv, file_name="uploaded_sales_data.csv", mime="text/csv")
        st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.warning("Please upload your dataset first.")