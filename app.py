import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# ---------------------------------
# PAGE CONFIGURATION
# ---------------------------------

st.set_page_config(
    page_title="AI Supply Chain Intelligence",
    page_icon="📦",
    layout="wide"
)

# ---------------------------------
# DARK THEME CSS
# ---------------------------------

st.markdown("""
<style>
.stApp {
    background-color: #101827;
    color: #F8FAFC;
}
[data-testid="stSidebar"] {
    background-color: #172235;
}
.block-container {
    padding-top: 1.5rem;
}
h1, h2, h3 {
    color: #F8FAFC !important;
}
.metric-card {
    background: #1D2B45;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #293B59;
}
[data-testid="stMetricValue"] {
    color: #A5B4FC;
}
</style>
""", unsafe_allow_html=True)

# ---------------------------------
# SAMPLE DATASET
# ---------------------------------

np.random.seed(42)

n = 500

df = pd.DataFrame({
    "Product": [f"P{str(i).zfill(4)}" for i in range(n)],
    "Current_Stock": np.random.randint(20, 500, n),
    "Daily_Sales": np.random.randint(2, 50, n),
    "Lead_Time": np.random.randint(1, 15, n),
    "Demand_Variability": np.random.uniform(0, 1, n),
    "Promotion": np.random.randint(0, 2, n)
})

df["Stockout_Risk"] = (
    df["Current_Stock"] <
    df["Daily_Sales"] * 7
).astype(int)

# ---------------------------------
# TRAIN RANDOM FOREST MODEL
# ---------------------------------

features = [
    "Current_Stock",
    "Daily_Sales",
    "Lead_Time",
    "Demand_Variability",
    "Promotion"
]

X = df[features]
y = df["Stockout_Risk"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

# ---------------------------------
# SIDEBAR NAVIGATION
# ---------------------------------

st.sidebar.title("🚀 AnjX Cognitive Engine")
st.sidebar.caption("AI Supply Chain Intelligence")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Inventory",
        "Forecast",
        "Production",
        "Reports"
    ]
)

st.sidebar.markdown("---")
st.sidebar.info("Powered by Random Forest ML")

# ---------------------------------
# DASHBOARD PAGE
# ---------------------------------

if page == "Dashboard":

    st.title("📦 AI Supply Chain Dashboard")
    st.caption("Inventory • Forecast • Production • Analytics")

    total_stock = df["Current_Stock"].sum()
    total_products = len(df)
    high_risk = int(df["Stockout_Risk"].sum())
    avg_sales = round(df["Daily_Sales"].mean(), 1)

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Inventory", f"{total_stock:,}")
    c2.metric("Total Products", total_products)
    c3.metric("Stockout Alerts", high_risk)
    c4.metric("Average Daily Sales", avg_sales)

    st.markdown("## Inventory Levels & Demand Forecast")

    col1, col2 = st.columns(2)

    with col1:
        stock_chart = df.head(10)

        fig = px.bar(
            stock_chart,
            x="Product",
            y="Current_Stock",
            title="Inventory Levels",
            color="Current_Stock",
            color_continuous_scale="Blues"
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#172235",
            plot_bgcolor="#172235"
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:
        demand_chart = df.head(20)

        fig = px.line(
            demand_chart,
            x="Product",
            y="Daily_Sales",
            title="Demand Forecast Overview",
            markers=True
        )

        fig.update_traces(line_color="#F43F5E")

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#172235",
            plot_bgcolor="#172235"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.markdown("## Inventory Consumption")

    consumption = df.head(30)

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=consumption["Product"],
        y=consumption["Current_Stock"],
        name="Available Stock",
        line=dict(color="#6366F1", width=3)
    ))

    fig.add_trace(go.Scatter(
        x=consumption["Product"],
        y=consumption["Daily_Sales"] * 7,
        name="7-Day Demand",
        line=dict(color="#F43F5E", width=3)
    ))

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#172235",
        plot_bgcolor="#172235",
        height=350
    )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("## Forecast Performance")

    performance = df.head(5).copy()

    performance["Forecast"] = performance["Daily_Sales"] * 7
    performance["Actual"] = performance["Current_Stock"]
    performance["Variance"] = (
        performance["Forecast"] - performance["Actual"]
    )

    st.dataframe(
        performance[
            ["Product", "Forecast", "Actual", "Variance"]
        ],
        use_container_width=True,
        hide_index=True
    )

# ---------------------------------
# INVENTORY PAGE
# ---------------------------------

elif page == "Inventory":

    st.title("📦 Inventory Management")

    search = st.text_input("Search Product ID")

    filtered = df.copy()

    if search:
        filtered = filtered[
            filtered["Product"].str.contains(
                search, case=False
            )
        ]

    st.dataframe(filtered, use_container_width=True)

    st.download_button(
        "Download Inventory CSV",
        filtered.to_csv(index=False),
        "inventory_data.csv",
        "text/csv"
    )

    st.markdown("### Inventory Summary")

    st.write("Products with low stock")

    low_stock = df[
        df["Current_Stock"] < df["Daily_Sales"] * 7
    ]

    st.dataframe(low_stock, use_container_width=True)

# ---------------------------------
# FORECAST PAGE
# ---------------------------------

elif page == "Forecast":

    st.title("📈 AI Demand & Stockout Forecast")

    st.write("Enter product information for an ML prediction.")

    stock = st.number_input(
        "Current Stock", min_value=0, value=100
    )

    sales = st.number_input(
        "Average Daily Sales", min_value=0, value=15
    )

    lead = st.number_input(
        "Supplier Lead Time (Days)",
        min_value=1, value=5
    )

    variability = st.slider(
        "Demand Variability", 0.0, 1.0, 0.3
    )

    promotion = st.selectbox(
        "Promotion Active?", [0, 1],
        format_func=lambda x: "Yes" if x == 1 else "No"
    )

    if st.button("Predict Stockout Risk"):

        sample = pd.DataFrame([{
            "Current_Stock": stock,
            "Daily_Sales": sales,
            "Lead_Time": lead,
            "Demand_Variability": variability,
            "Promotion": promotion
        }])

        result = model.predict(sample)[0]
        probability = model.predict_proba(sample)[0][1]

        st.metric(
            "Stockout Risk Probability",
            f"{probability * 100:.1f}%"
        )

        if result == 1:
            st.error("⚠️ High stockout risk predicted!")
            st.warning("Review inventory and consider reordering.")
        else:
            st.success("Stockout risk is currently low.")

        st.progress(float(probability))

# ---------------------------------
# PRODUCTION PAGE
# ---------------------------------

elif page == "Production":

    st.title("🏭 Production Planning")

    production = df.head(10).copy()

    production["Required_Production"] = np.maximum(
        production["Daily_Sales"] * 7
        - production["Current_Stock"],
        0
    )

    st.dataframe(
        production[
            ["Product", "Current_Stock",
             "Daily_Sales", "Required_Production"]
        ],
        use_container_width=True
    )

    fig = px.bar(
        production,
        x="Product",
        y="Required_Production",
        title="Suggested Production Quantity",
        color="Required_Production",
        color_continuous_scale="Reds"
    )

    fig.update_layout(template="plotly_dark")

    st.plotly_chart(fig, use_container_width=True)

# ---------------------------------
# REPORTS PAGE
# ---------------------------------

elif page == "Reports":

    st.title("📊 Supply Chain Reports")

    st.metric("Random Forest Test Accuracy",
              f"{accuracy * 100:.2f}%")

    st.write("Stockout Risk Distribution")

    risk = df["Stockout_Risk"].value_counts().reset_index()
    risk.columns = ["Risk", "Products"]
    risk["Risk"] = risk["Risk"].map({
        0: "Low Risk",
        1: "High Risk"
    })

    fig = px.pie(
        risk,
        names="Risk",
        values="Products",
        title="Inventory Risk Distribution",
        color_discrete_sequence=["#6366F1", "#F43F5E"]
    )

    fig.update_layout(template="plotly_dark")

    st.plotly_chart(fig, use_container_width=True)

    st.download_button(
        "Download Full Supply Chain Report",
        df.to_csv(index=False),
        "supply_chain_report.csv",
        "text/csv"
    )

# ---------------------------------
# FOOTER
# ---------------------------------

st.markdown("---")
st.caption(
    "AI Supply Chain Management System | "
    "Random Forest Machine Learning | Academic Project"
)
