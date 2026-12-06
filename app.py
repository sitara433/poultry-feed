import streamlit as st
import pandas as pd
import numpy as np
from scipy.optimize import linprog

st.set_page_config(page_title="Poultry Feed Formulator (PK)", layout="wide")

st.title("Least-Cost Poultry Feed Formulation System")
st.caption("Linear Programming (LP) Ration Solver | Built for Pakistani Feed Mills & Nutritionists")

# 1. DEFAULT PAKISTANI INGREDIENT MATRIX
default_ingredients = pd.DataFrame([
    ["Yellow Maize (Corn)",      88.0,  0.0, 65.0, 3350,  8.5, 0.24, 0.34, 0.29, 0.02, 0.08, 0.02, 0.33, 0.05],
    ["Broken Rice (Tota)",       82.0,  0.0, 25.0, 3150,  8.0, 0.25, 0.32, 0.26, 0.03, 0.09, 0.03, 0.25, 0.04],
    ["Wheat Bran",               65.0,  0.0, 10.0, 1650, 15.0, 0.52, 0.50, 0.44, 0.12, 0.25, 0.04, 1.15, 0.07],
    ["Soybean Meal (46% CP)",   185.0,  0.0, 40.0, 2240, 46.0, 2.68, 1.18, 1.63, 0.30, 0.24, 0.02, 2.05, 0.05],
    ["Canola Meal (36% CP)",    115.0,  0.0, 12.0, 2000, 36.0, 1.75, 1.35, 1.38, 0.65, 0.30, 0.05, 1.20, 0.08],
    ["Sunflower Meal (32% CP)",  95.0,  0.0, 10.0, 1750, 32.0, 1.05, 1.15, 1.05, 0.38, 0.25, 0.03, 1.10, 0.10],
    ["Corn Gluten Meal (60%)",  210.0,  0.0,  8.0, 3720, 60.0, 0.95, 2.25, 1.90, 0.05, 0.15, 0.03, 0.18, 0.06],
    ["Fish Meal (Local 52%)",   240.0,  0.0,  5.0, 2650, 52.0, 3.60, 1.85, 2.05, 4.50, 2.40, 0.75, 0.70, 0.90],
    ["Soybean / Veg Oil",       390.0,  1.0,  6.0, 8800,  0.0, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00],
    ["Limestone (Marble Chips)", 12.0,  0.0, 10.0,    0,  0.0, 0.00, 0.00, 0.00,38.00, 0.00, 0.05, 0.00, 0.02],
    ["Di-Calcium Phosphate",    165.0,  0.0,  4.0,    0,  0.0, 0.00, 0.00, 0.00,22.00,18.00, 0.05, 0.00, 0.02],
    ["L-Lysine HCl",            480.0,  0.0,  0.8, 3400, 94.0,78.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00,19.00],
    ["DL-Methionine",           820.0,  0.0,  0.6, 3680, 58.0, 0.00,99.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00],
    ["L-Threonine",             540.0,  0.0,  0.5, 3200, 72.0, 0.00, 0.00,98.00, 0.00, 0.00, 0.00, 0.00, 0.00],
    ["Common Salt (NaCl)",       18.0,  0.1,  0.5,    0,  0.0, 0.00, 0.00, 0.00, 0.00, 0.00,39.00, 0.00,60.00],
    ["Sodium Bicarbonate",      110.0,  0.0,  0.5,    0,  0.0, 0.00, 0.00, 0.00, 0.00, 0.00,27.00, 0.00, 0.00],
    ["Vitamin-Mineral Premix",  650.0,  0.5,  0.5,    0,  0.0, 0.00, 0.00, 0.00,15.00, 0.00, 0.00, 0.00, 0.00],
], columns=[
    "Ingredient", "Price_PKR", "Min_Pct", "Max_Pct", "AME", "CP",
    "Dig_Lys", "Dig_MetCys", "Dig_Thr", "Ca", "AvP", "Na", "K", "Cl"
])

# 2. BIRD NUTRIENT PROFILES
PROFILES = {
    "Broiler Pre-Starter (0-10d)": {
        "AME_min": 2975, "AME_max": 3050, "CP_min": 22.5, "CP_max": 24.5,
        "Dig_Lys_min": 1.28, "MetCys_Lys_ratio": 0.74, "Thr_Lys_ratio": 0.65,
        "AvP_min": 0.48, "Ca_AvP_min": 1.95, "Ca_AvP_max": 2.10,
        "DEB_min": 220, "DEB_max": 260
    },
    "Broiler Grower (11-24d)": {
        "AME_min": 3075, "AME_max": 3150, "CP_min": 20.5, "CP_max": 22.5,
        "Dig_Lys_min": 1.15, "MetCys_Lys_ratio": 0.75, "Thr_Lys_ratio": 0.66,
        "AvP_min": 0.43, "Ca_AvP_min": 1.95, "Ca_AvP_max": 2.10,
        "DEB_min": 220, "DEB_max": 255
    },
    "Broiler Finisher (25d+)": {
        "AME_min": 3175, "AME_max": 3250, "CP_min": 18.5, "CP_max": 20.5,
        "Dig_Lys_min": 1.02, "MetCys_Lys_ratio": 0.76, "Thr_Lys_ratio": 0.67,
        "AvP_min": 0.38, "Ca_AvP_min": 1.95, "Ca_AvP_max": 2.10,
        "DEB_min": 215, "DEB_max": 250
    },
    "Commercial Layer Peak": {
        "AME_min": 2750, "AME_max": 2850, "CP_min": 16.5, "CP_max": 18.5,
        "Dig_Lys_min": 0.78, "MetCys_Lys_ratio": 0.84, "Thr_Lys_ratio": 0.70,
        "AvP_min": 0.40, "Ca_AvP_min": 8.50, "Ca_AvP_max": 10.00,
        "DEB_min": 200, "DEB_max": 250
    }
}

# 3. SIDEBAR CONTROLS
st.sidebar.header("1. Select Bird Phase & Batch")
selected_phase = st.sidebar.selectbox("Bird Type / Phase", list(PROFILES.keys()))
batch_size_kg = st.sidebar.number_input("Mixer Batch Size (kg)", min_value=100, max_value=10000, value=1000, step=100)
bag_weight_kg = st.sidebar.number_input("Bag Weight (kg)", min_value=10, max_value=100, value=50, step=5)

st.sidebar.header("2. Edit Nutritional Targets")
spec = PROFILES[selected_phase].copy()
spec["AME_min"] = st.sidebar.number_input("Min AME (kcal/kg)", value=float(spec["AME_min"]), step=25.0)
spec["CP_min"] = st.sidebar.number_input("Min Crude Protein (%)", value=float(spec["CP_min"]), step=0.5)
spec["Dig_Lys_min"] = st.sidebar.number_input("Min Dig. Lysine (%)", value=float(spec["Dig_Lys_min"]), step=0.02)
spec["AvP_min"] = st.sidebar.number_input("Min Available P (%)", value=float(spec["AvP_min"]), step=0.02)
spec["Ca_AvP_min"] = st.sidebar.number_input("Min Ca:AvP Ratio", value=float(spec["Ca_AvP_min"]), step=0.1)
spec["Ca_AvP_max"] = st.sidebar.number_input("Max Ca:AvP Ratio", value=float(spec["Ca_AvP_max"]), step=0.1)
spec["DEB_min"] = st.sidebar.number_input("Min DEB (mEq/kg)", value=float(spec["DEB_min"]), step=5.0)
spec["DEB_max"] = st.sidebar.number_input("Max DEB (mEq/kg)", value=float(spec["DEB_max"]), step=5.0)

# 4. EDITABLE INGREDIENT MATRIX
st.subheader("Step 1: Update Live Ingredient Prices (PKR/kg) & Matrix")
df = st.data_editor(default_ingredients, num_rows="dynamic", use_container_width=True)
df["DEB_mEq"] = (df["Na"] * 434.98) + (df["K"] * 255.74) - (df["Cl"] * 282.06)

# 5. LINEAR PROGRAMMING SOLVER
def solve_ration(ing_df, targets):
    n = len(ing_df)
    c = ing_df["Price_PKR"].values
    A_eq = [np.ones(n)]
    b_eq = [1.0]
    A_ub = []
    b_ub = []

    A_ub.append(-ing_df["AME"].values);     b_ub.append(-targets["AME_min"])
    A_ub.append(ing_df["AME"].values);      b_ub.append(targets["AME_max"])
    A_ub.append(-ing_df["CP"].values);      b_ub.append(-targets["CP_min"])
    A_ub.append(ing_df["CP"].values);       b_ub.append(targets["CP_max"])
    A_ub.append(-ing_df["Dig_Lys"].values); b_ub.append(-targets["Dig_Lys_min"])
    A_ub.append(-ing_df["AvP"].values);     b_ub.append(-targets["AvP_min"])

    A_ub.append(targets["MetCys_Lys_ratio"] * ing_df["Dig_Lys"].values - ing_df["Dig_MetCys"].values)
    b_ub.append(0.0)

    A_ub.append(targets["Thr_Lys_ratio"] * ing_df["Dig_Lys"].values - ing_df["Dig_Thr"].values)
    b_ub.append(0.0)

    A_ub.append(targets["Ca_AvP_min"] * ing_df["AvP"].values - ing_df["Ca"].values)
    b_ub.append(0.0)
    A_ub.append(ing_df["Ca"].values - targets["Ca_AvP_max"] * ing_df["AvP"].values)
    b_ub.append(0.0)

    A_ub.append(-ing_df["DEB_mEq"].values); b_ub.append(-targets["DEB_min"])
    A_ub.append(ing_df["DEB_mEq"].values);  b_ub.append(targets["DEB_max"])

    bounds = list(zip(ing_df["Min_Pct"].values / 100.0, ing_df["Max_Pct"].values / 100.0))
    res = linprog(c, A_ub=np.array(A_ub), b_ub=np.array(b_ub), A_eq=np.array(A_eq), b_eq=np.array(b_eq), bounds=bounds, method="highs")
    return res

# 6. RUN SOLVER & DISPLAY OUTPUTS
if st.button("Formulate Least-Cost Ration", type="primary"):
    result = solve_ration(df, spec)

    if result.success:
        x = result.x
        df["Inclusion_Pct"] = np.round(x * 100, 3)
        df["Batch_kg"] = np.round(x * batch_size_kg, 2)
        df["Cost_Contribution_PKR"] = np.round(x * df["Price_PKR"], 2)
        df["Shadow_Price_PKR"] = np.round(result.lower.marginals, 2)

        cost_per_kg = result.fun
        cost_per_bag = cost_per_kg * bag_weight_kg
        cost_per_ton = cost_per_kg * 1000

        st.success("Optimal Least-Cost Formula Found!")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Cost per kg", f"PKR {cost_per_kg:,.2f}")
        m2.metric(f"Cost per {bag_weight_kg} kg Bag", f"PKR {cost_per_bag:,.2f}")
        m3.metric("Cost per Metric Ton", f"PKR {cost_per_ton:,.0f}")
        m4.metric("Total Formula Weight", f"{df['Inclusion_Pct'].sum():.2f} %")

        tab1, tab2, tab3 = st.tabs(["Formula & Batch Sheet", "Achieved Nutrient Profile", "Shadow Pricing"])

        with tab1:
            active_df = df[df["Inclusion_Pct"] > 0.001][
                ["Ingredient", "Price_PKR", "Inclusion_Pct", "Batch_kg", "Cost_Contribution_PKR"]
            ].sort_values(by="Inclusion_Pct", ascending=False)
            active_df["Mixing_Section"] = np.where(active_df["Batch_kg"] >= 20, "Macro (Bin Add)", "Micro (Hand Add)")
            st.dataframe(active_df, use_container_width=True, hide_index=True)

            csv_data = active_df.to_csv(index=False).encode("utf-8")
            st.download_button("Download Mill Batch Sheet (CSV)", csv_data, f"{selected_phase}_batch.csv", "text/csv")

        with tab2:
            achieved_ame = np.sum(x * df["AME"])
            achieved_cp = np.sum(x * df["CP"])
            achieved_lys = np.sum(x * df["Dig_Lys"])
            achieved_metcys = np.sum(x * df["Dig_MetCys"])
            achieved_thr = np.sum(x * df["Dig_Thr"])
            achieved_ca = np.sum(x * df["Ca"])
            achieved_avp = np.sum(x * df["AvP"])
            achieved_deb = np.sum(x * df["DEB_mEq"])

            summary_nutrients = pd.DataFrame([
                ["AME (kcal/kg)", round(achieved_ame, 1), f"{spec['AME_min']} - {spec['AME_max']}"],
                ["Crude Protein (%)", round(achieved_cp, 2), f"{spec['CP_min']} - {spec['CP_max']}"],
                ["Dig. Lysine (%)", round(achieved_lys, 3), f">= {spec['Dig_Lys_min']}"],
                ["Dig. Met+Cys : Lys Ratio", round(achieved_metcys / achieved_lys, 2), f">= {spec['MetCys_Lys_ratio']}"],
                ["Dig. Threonine : Lys Ratio", round(achieved_thr / achieved_lys, 2), f">= {spec['Thr_Lys_ratio']}"],
                ["Calcium (%)", round(achieved_ca, 2), "Linked to Ca:AvP"],
                ["Available Phosphorus (%)", round(achieved_avp, 2), f">= {spec['AvP_min']}"],
                ["Ca : AvP Ratio", round(achieved_ca / achieved_avp, 2), f"{spec['Ca_AvP_min']} - {spec['Ca_AvP_max']}"],
                ["DEB (mEq/kg)", round(achieved_deb, 1), f"{spec['DEB_min']} - {spec['DEB_max']}"],
            ], columns=["Nutrient / Ratio", "Achieved Value", "Target Spec"])
st.dataframe(summary_nutrients, use_container_width=True, hide_index=True)
with tab3:
rejected = df[df["Inclusion_Pct"] <= 0.001][["Ingredient", "Price_PKR", "Shadow_Price_PKR"]].copy()
rejected["Target_Entry_Price_PKR"] = np.round(rejected["Price_PKR"] - rejected["Shadow_Price_PKR"], 2)
st.write("Ingredients currently at 0% inclusion and the price they must drop to before entering the formula:")
st.dataframe(rejected, use_container_width=True, hide_index=True)
else:
st.error("Infeasible Solution: No combination of ingredients can satisfy all constraints simultaneously.")
st.info("Tip: Try relaxing Max ingredient caps (e.g., Soybean Meal or Corn), widening AME/CP bounds, or checking Ca:AvP limits.")