import streamlit as st
import pandas as pd
import numpy as np
from scipy.optimize import linprog

st.set_page_config(page_title="Poultry Feed Formulation ERP (PK)", layout="wide")

if "saved_formulas" not in st.session_state:
    st.session_state["saved_formulas"] = {}

# ---------------------------------------------------------
# 1. BIRD GENETICS & NUTRIENT REQUIREMENT PROFILES
# ---------------------------------------------------------
PROFILES = {
    "Broiler Pre-Starter (0-10d | Ross 308 / Cobb 500)": {
        "AME_min": 2975, "AME_max": 3050, "CP_min": 22.5, "CP_max": 24.5,
        "Dig_Lys_min": 1.28, "MetCys_Lys_ratio": 0.74, "Thr_Lys_ratio": 0.65,
        "AvP_min": 0.48, "Ca_AvP_min": 1.95, "Ca_AvP_max": 2.10,
        "DEB_min": 220, "DEB_max": 260, "CF_max": 4.0, "Linoleic_min": 1.20
    },
    "Broiler Starter (11-21d | Ross 308 / Cobb 500)": {
        "AME_min": 3050, "AME_max": 3125, "CP_min": 21.0, "CP_max": 23.0,
        "Dig_Lys_min": 1.18, "MetCys_Lys_ratio": 0.75, "Thr_Lys_ratio": 0.66,
        "AvP_min": 0.45, "Ca_AvP_min": 1.95, "Ca_AvP_max": 2.10,
        "DEB_min": 220, "DEB_max": 255, "CF_max": 4.5, "Linoleic_min": 1.15
    },
    "Broiler Grower (22-35d | Ross 308 / Cobb 500)": {
        "AME_min": 3125, "AME_max": 3200, "CP_min": 19.5, "CP_max": 21.5,
        "Dig_Lys_min": 1.08, "MetCys_Lys_ratio": 0.76, "Thr_Lys_ratio": 0.67,
        "AvP_min": 0.41, "Ca_AvP_min": 1.95, "Ca_AvP_max": 2.10,
        "DEB_min": 215, "DEB_max": 250, "CF_max": 5.0, "Linoleic_min": 1.00
    },
    "Broiler Finisher (36d+ | Ross 308 / Cobb 500)": {
        "AME_min": 3200, "AME_max": 3275, "CP_min": 18.0, "CP_max": 20.0,
        "Dig_Lys_min": 0.98, "MetCys_Lys_ratio": 0.77, "Thr_Lys_ratio": 0.68,
        "AvP_min": 0.38, "Ca_AvP_min": 1.95, "Ca_AvP_max": 2.10,
        "DEB_min": 210, "DEB_max": 250, "CF_max": 5.0, "Linoleic_min": 1.00
    },
    "Commercial Layer Peak (Hy-Line / Lohmann)": {
        "AME_min": 2750, "AME_max": 2850, "CP_min": 16.5, "CP_max": 18.5,
        "Dig_Lys_min": 0.78, "MetCys_Lys_ratio": 0.84, "Thr_Lys_ratio": 0.70,
        "AvP_min": 0.40, "Ca_AvP_min": 8.50, "Ca_AvP_max": 10.00,
        "DEB_min": 200, "DEB_max": 250, "CF_max": 5.5, "Linoleic_min": 1.50
    },
    "Broiler Breeder Laying": {
        "AME_min": 2750, "AME_max": 2850, "CP_min": 15.0, "CP_max": 16.5,
        "Dig_Lys_min": 0.65, "MetCys_Lys_ratio": 0.82, "Thr_Lys_ratio": 0.70,
        "AvP_min": 0.38, "Ca_AvP_min": 7.50, "Ca_AvP_max": 9.00,
        "DEB_min": 200, "DEB_max": 245, "CF_max": 6.0, "Linoleic_min": 1.25
    },
    "Japanese Quail (Grower/Layer)": {
        "AME_min": 2850, "AME_max": 2950, "CP_min": 20.0, "CP_max": 23.0,
        "Dig_Lys_min": 1.05, "MetCys_Lys_ratio": 0.76, "Thr_Lys_ratio": 0.66,
        "AvP_min": 0.45, "Ca_AvP_min": 5.00, "Ca_AvP_max": 6.50,
        "DEB_min": 210, "DEB_max": 250, "CF_max": 5.0, "Linoleic_min": 1.10
    }
}

# ---------------------------------------------------------
# 2. DEFAULT INGREDIENT MASTER DATABASE (WITH PROXIMATES & ANFs)
# ---------------------------------------------------------
default_ingredients = pd.DataFrame([
    ["Yellow Maize (Corn)",      88.0,  0.0, 65.0, 3350,  8.5, 0.24, 0.34, 0.29, 0.02, 0.08, 0.02, 0.33, 0.05, 88.0, 3.8, 2.2, 1.90, "Mycotoxin check"],
    ["Broken Rice (Tota)",       82.0,  0.0, 25.0, 3150,  8.0, 0.25, 0.32, 0.26, 0.03, 0.09, 0.03, 0.25, 0.04, 88.5, 1.5, 1.0, 0.45, "Low ANF"],
    ["Wheat Bran",               65.0,  0.0, 10.0, 1650, 15.0, 0.52, 0.50, 0.44, 0.12, 0.25, 0.04, 1.15, 0.07, 89.0, 4.0, 9.5, 1.70, "High NSP / Phytate"],
    ["Soybean Meal (46% CP)",   185.0,  0.0, 40.0, 2240, 46.0, 2.68, 1.18, 1.63, 0.30, 0.24, 0.02, 2.05, 0.05, 89.5, 1.8, 5.5, 0.60, "Trypsin inhibitors"],
    ["Canola Meal (36% CP)",    115.0,  0.0, 12.0, 2000, 36.0, 1.75, 1.35, 1.38, 0.65, 0.30, 0.05, 1.20, 0.08, 90.0, 2.8,11.0, 0.55, "Glucosinolates"],
    ["Sunflower Meal (32% CP)",  95.0,  0.0, 10.0, 1750, 32.0, 1.05, 1.15, 1.05, 0.38, 0.25, 0.03, 1.10, 0.10, 90.5, 2.0,18.5, 0.85, "High Crude Fiber"],
    ["Corn Gluten Meal (60%)",  210.0,  0.0,  8.0, 3720, 60.0, 0.95, 2.25, 1.90, 0.05, 0.15, 0.03, 0.18, 0.06, 91.0, 2.5, 1.5, 1.10, "Low ANF"],
    ["Fish Meal (Local 52%)",   240.0,  0.0,  5.0, 2650, 52.0, 3.60, 1.85, 2.05, 4.50, 2.40, 0.75, 0.70, 0.90, 92.0, 8.5, 0.5, 0.20, "Biogenic amines"],
    ["Soybean / Veg Oil",       390.0,  1.0,  6.0, 8800,  0.0, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 99.5,99.0, 0.0,51.00, "Peroxide check"],
    ["Limestone (Marble Chips)", 12.0,  0.0, 10.0,    0,  0.0, 0.00, 0.00, 0.00,38.00, 0.00, 0.05, 0.00, 0.02, 99.0, 0.0, 0.0, 0.00, "None"],
    ["Di-Calcium Phosphate",    165.0,  0.0,  4.0,    0,  0.0, 0.00, 0.00, 0.00,22.00,18.00, 0.05, 0.00, 0.02, 98.0, 0.0, 0.0, 0.00, "Fluorine check"],
    ["L-Lysine HCl",            480.0,  0.0,  0.8, 3400, 94.0,78.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00,19.00, 99.0, 0.0, 0.0, 0.00, "None"],
    ["DL-Methionine",           820.0,  0.0,  0.6, 3680, 58.0, 0.00,99.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 99.5, 0.0, 0.0, 0.00, "None"],
    ["L-Threonine",             540.0,  0.0,  0.5, 3200, 72.0, 0.00, 0.00,98.00, 0.00, 0.00, 0.00, 0.00, 0.00, 99.0, 0.0, 0.0, 0.00, "None"],
    ["Common Salt (NaCl)",       18.0,  0.1,  0.5,    0,  0.0, 0.00, 0.00, 0.00, 0.00, 0.00,39.00, 0.00,60.00, 99.5, 0.0, 0.0, 0.00, "None"],
    ["Sodium Bicarbonate",      110.0,  0.0,  0.5,    0,  0.0, 0.00, 0.00, 0.00, 0.00, 0.00,27.00, 0.00, 0.00, 99.5, 0.0, 0.0, 0.00, "None"],
    ["Custom Premix Blend",     650.0,  0.5,  0.5,    0,  0.0, 0.00, 0.00, 0.00,15.00, 0.00, 0.00, 0.00, 0.00, 98.0, 0.0, 0.0, 0.00, "Micro-add"],
], columns=[
    "Ingredient", "Price_PKR", "Min_Pct", "Max_Pct", "AME", "CP",
    "Dig_Lys", "Dig_MetCys", "Dig_Thr", "Ca", "AvP", "Na", "K", "Cl",
    "DM", "Fat", "Fiber", "Linoleic", "ANF_Risk"
])
# ---------------------------------------------------------
# 3. SIDEBAR: ROLE MODE, BIRD SPECS & ENZYME UPLIFTS
# ---------------------------------------------------------
st.sidebar.title("Control Panel")
user_role = st.sidebar.radio("User Mode", ["Nutritionist Mode (Full Access)", "Mill Operator / Farmer Mode"])

st.sidebar.header("1. Bird Genetics & Environment")
selected_phase = st.sidebar.selectbox("Bird Type / Phase", list(PROFILES.keys()))
feed_form = st.sidebar.selectbox("Feed Form", ["Pellet / Crumble", "Mash"])
heat_stress = st.sidebar.checkbox("Summer Heat Stress Mode (>35°C)", value=False)
batch_size_kg = st.sidebar.number_input("Mixer Batch Size (kg)", min_value=100, max_value=10000, value=1000, step=100)
bag_weight_kg = st.sidebar.number_input("Bag Weight (kg)", min_value=10, max_value=100, value=50, step=5)

spec = PROFILES[selected_phase].copy()
if heat_stress:
    spec["AME_min"] += 50
    spec["AME_max"] += 50
    spec["Dig_Lys_min"] = round(spec["Dig_Lys_min"] * 1.04, 3)
    spec["DEB_min"] = max(spec["DEB_min"], 240)
    spec["DEB_max"] = max(spec["DEB_max"], 275)

if feed_form == "Mash":
    spec["AME_min"] -= 40
    spec["AME_max"] -= 40

st.sidebar.header("2. Exogenous Enzyme Uplifts")
use_phytase = st.sidebar.checkbox("Phytase (1000 FTU/kg)", value=True)
use_protease = st.sidebar.checkbox("Exogenous Protease", value=False)
use_nspase = st.sidebar.checkbox("NSPase / Xylanase", value=False)

if user_role == "Nutritionist Mode (Full Access)":
    st.sidebar.header("3. Fine-Tune Nutrient Bounds")
    spec["AME_min"] = st.sidebar.number_input("Min AME (kcal/kg)", value=float(spec["AME_min"]), step=25.0)
    spec["CP_min"] = st.sidebar.number_input("Min Crude Protein (%)", value=float(spec["CP_min"]), step=0.5)
    spec["Dig_Lys_min"] = st.sidebar.number_input("Min Dig. Lysine (%)", value=float(spec["Dig_Lys_min"]), step=0.02)
    spec["AvP_min"] = st.sidebar.number_input("Min Available P (%)", value=float(spec["AvP_min"]), step=0.02)
    spec["Ca_AvP_min"] = st.sidebar.number_input("Min Ca:AvP Ratio", value=float(spec["Ca_AvP_min"]), step=0.1)
    spec["Ca_AvP_max"] = st.sidebar.number_input("Max Ca:AvP Ratio", value=float(spec["Ca_AvP_max"]), step=0.1)
    spec["CF_max"] = st.sidebar.number_input("Max Crude Fiber (%)", value=float(spec["CF_max"]), step=0.5)
    spec["DEB_min"] = st.sidebar.number_input("Min DEB (mEq/kg)", value=float(spec["DEB_min"]), step=5.0)
    spec["DEB_max"] = st.sidebar.number_input("Max DEB (mEq/kg)", value=float(spec["DEB_max"]), step=5.0)

# ---------------------------------------------------------
# 4. MAIN HEADER, PREMIX SUB-FORMULATOR & INGREDIENT MATRIX
# ---------------------------------------------------------
st.title("🐔 Poultry Feed Formulation & Mill Management System")
st.caption("Linear Programming (LP) Ration Solver | Enzyme Uplifts | Premix Builder | Bilingual Advisor")

with st.expander("🧪 Premix & Micro-Ingredient Sub-Formulator (Optional — Updates 'Custom Premix Blend' Price)", expanded=False):
    st.write("Build your custom Vitamin-Mineral + Coccidiostat + Toxin Binder premix (per 100 kg premix batch):")
    default_premix = pd.DataFrame([
        ["Vitamin-Mineral Concentrate", 40.0, 950.0],
        ["Choline Chloride (60%)",      25.0, 320.0],
        ["Coccidiostat (Salinomycin)",  10.0, 1100.0],
        ["Toxin Binder (Bentonite/MOS)",15.0, 280.0],
        ["Limestone Carrier",           10.0,  12.0],
    ], columns=["Micro_Ingredient", "Inclusion_kg_per_100kg", "Price_PKR_kg"])
    premix_df = st.data_editor(default_premix, num_rows="dynamic", use_container_width=True, key="premix_editor")
    total_premix_wt = premix_df["Inclusion_kg_per_100kg"].sum()
    if total_premix_wt > 0:
        calculated_premix_cost = (premix_df["Inclusion_kg_per_100kg"] * premix_df["Price_PKR_kg"]).sum() / total_premix_wt
        st.info(f"Calculated Custom Premix Cost: **PKR {calculated_premix_cost:,.2f} / kg** (Total weight: {total_premix_wt:.1f} kg)")
    else:
        calculated_premix_cost = 650.0

st.subheader("Step 1: Ingredient Prices (PKR/kg), Inclusion Caps & Matrix")
working_ingredients = default_ingredients.copy()
working_ingredients.loc[working_ingredients["Ingredient"] == "Custom Premix Blend", "Price_PKR"] = round(calculated_premix_cost, 2)

if user_role == "Mill Operator / Farmer Mode":
    st.info("Mill Operator Mode: Update today's market prices (PKR/kg) and max limits below.")
    edited_simple = st.data_editor(
        working_ingredients[["Ingredient", "Price_PKR", "Min_Pct", "Max_Pct"]],
        use_container_width=True, hide_index=True
    )
    working_ingredients[["Price_PKR", "Min_Pct", "Max_Pct"]] = edited_simple[["Price_PKR", "Min_Pct", "Max_Pct"]]
    df = working_ingredients
else:
    df = st.data_editor(working_ingredients, num_rows="dynamic", use_container_width=True)

df["DEB_mEq"] = (df["Na"] * 434.98) + (df["K"] * 255.74) - (df["Cl"] * 282.06)
# ---------------------------------------------------------
# 5. LINEAR PROGRAMMING SOLVER (WITH ENZYME MATRIX UPLIFTS)
# ---------------------------------------------------------
def solve_ration(ing_df, targets, phytase=False, protease=False, nspase=False):
    n = len(ing_df)
    c = ing_df["Price_PKR"].values
    A_eq = [np.ones(n)]
    b_eq = [1.0]
    A_ub = []
    b_ub = []

    # Dynamic Enzyme Nutrient Releases (applied to effective nutrient targets without double-counting)
    ame_uplift = (55 if nspase else 0) + (35 if protease else 0) + (20 if phytase else 0)
    avp_uplift = 0.14 if phytase else 0.0
    ca_uplift = 0.15 if phytase else 0.0
    na_uplift = 0.02 if phytase else 0.0
    lys_uplift = (0.025 if protease else 0.0) + (0.012 if phytase else 0.0)
    metcys_uplift = (0.020 if protease else 0.0) + (0.010 if phytase else 0.0)
    thr_uplift = (0.022 if protease else 0.0) + (0.012 if phytase else 0.0)
    deb_uplift = na_uplift * 434.98

    # Effective arrays including enzyme contributions per unit of feed
    eff_ame = ing_df["AME"].values + ame_uplift
    eff_cp = ing_df["CP"].values + (0.65 if protease else 0.0)
    eff_lys = ing_df["Dig_Lys"].values + lys_uplift
    eff_metcys = ing_df["Dig_MetCys"].values + metcys_uplift
    eff_thr = ing_df["Dig_Thr"].values + thr_uplift
    eff_ca = ing_df["Ca"].values + ca_uplift
    eff_avp = ing_df["AvP"].values + avp_uplift
    eff_deb = ing_df["DEB_mEq"].values + deb_uplift

    # Nutrient Bounds
    A_ub.append(-eff_ame);    b_ub.append(-targets["AME_min"])
    A_ub.append(eff_ame);     b_ub.append(targets["AME_max"])
    A_ub.append(-eff_cp);     b_ub.append(-targets["CP_min"])
    A_ub.append(eff_cp);      b_ub.append(targets["CP_max"])
    A_ub.append(-eff_lys);    b_ub.append(-targets["Dig_Lys_min"])
    A_ub.append(-eff_avp);    b_ub.append(-targets["AvP_min"])
    A_ub.append(ing_df["Fiber"].values); b_ub.append(targets["CF_max"])

    # Ideal Protein Ratios
    A_ub.append(targets["MetCys_Lys_ratio"] * eff_lys - eff_metcys); b_ub.append(0.0)
    A_ub.append(targets["Thr_Lys_ratio"] * eff_lys - eff_thr);       b_ub.append(0.0)

    # Ca : AvP Ratio Bounds
    A_ub.append(targets["Ca_AvP_min"] * eff_avp - eff_ca); b_ub.append(0.0)
    A_ub.append(eff_ca - targets["Ca_AvP_max"] * eff_avp); b_ub.append(0.0)

    # Dietary Electrolyte Balance (DEB)
    A_ub.append(-eff_deb); b_ub.append(-targets["DEB_min"])
    A_ub.append(eff_deb);  b_ub.append(targets["DEB_max"])

    bounds = list(zip(ing_df["Min_Pct"].values / 100.0, ing_df["Max_Pct"].values / 100.0))
    res = linprog(c, A_ub=np.array(A_ub), b_ub=np.array(b_ub), A_eq=np.array(A_eq), b_eq=np.array(b_eq), bounds=bounds, method="highs")
    uplifts = {"AME": ame_uplift, "AvP": avp_uplift, "Ca": ca_uplift, "Lys": lys_uplift, "MetCys": metcys_uplift, "Thr": thr_uplift, "DEB": deb_uplift}
    return res, uplifts

# ---------------------------------------------------------
# 6. SOLVE & DISPLAY KPI METRICS
# ---------------------------------------------------------
formula_label = st.text_input("Formula Name / Version Tag", value=f"{selected_phase.split('(')[0].strip()} - v1")

if st.button("🚀 Formulate Least-Cost Ration", type="primary"):
    result, uplifts = solve_ration(df, spec, use_phytase, use_protease, use_nspase)

    if result.success:
        x = result.x
        df["Inclusion_Pct"] = np.round(x * 100, 3)
        df["Batch_kg"] = np.round(x * batch_size_kg, 2)
        df["Cost_PKR"] = np.round(x * df["Price_PKR"], 2)
        df["Shadow_Price_PKR"] = np.round(result.lower.marginals, 2)

        cost_per_kg = result.fun
        cost_per_bag = cost_per_kg * bag_weight_kg
        cost_per_ton = cost_per_kg * 1000

        st.success(f"Optimal Least-Cost Formula Solved for **{formula_label}**!")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Cost per kg", f"PKR {cost_per_kg:,.2f}")
        m2.metric(f"Cost per {bag_weight_kg} kg Bag", f"PKR {cost_per_bag:,.2f}")
        m3.metric("Cost per Metric Ton", f"PKR {cost_per_ton:,.0f}")
        m4.metric("Total Batch Weight", f"{df['Batch_kg'].sum():,.1f} kg")
        # ---------------------------------------------------------
        # 7. OUTPUT TABS: BATCH SHEET, NUTRIENTS, SHADOW, TAG, COMPARE & ADVISOR
        # ---------------------------------------------------------
        achieved_ame = np.sum(x * df["AME"]) + uplifts["AME"]
        achieved_cp = np.sum(x * df["CP"]) + (0.65 if use_protease else 0.0)
        achieved_lys = np.sum(x * df["Dig_Lys"]) + uplifts["Lys"]
        achieved_metcys = np.sum(x * df["Dig_MetCys"]) + uplifts["MetCys"]
        achieved_thr = np.sum(x * df["Dig_Thr"]) + uplifts["Thr"]
        achieved_ca = np.sum(x * df["Ca"]) + uplifts["Ca"]
        achieved_avp = np.sum(x * df["AvP"]) + uplifts["AvP"]
        achieved_deb = np.sum(x * df["DEB_mEq"]) + uplifts["DEB"]
        achieved_fat = np.sum(x * df["Fat"])
        achieved_fiber = np.sum(x * df["Fiber"])
        achieved_dm = np.sum(x * df["DM"])
        achieved_linoleic = np.sum(x * df["Linoleic"])

        # Save formula to session history for side-by-side comparison
        st.session_state["saved_formulas"][formula_label] = {
            "Cost/kg (PKR)": round(cost_per_kg, 2),
            f"Cost/{bag_weight_kg}kg Bag": round(cost_per_bag, 2),
            "AME (kcal/kg)": round(achieved_ame, 1),
            "Crude Protein (%)": round(achieved_cp, 2),
            "Dig. Lysine (%)": round(achieved_lys, 3),
            "Calcium (%)": round(achieved_ca, 2),
            "Avail. Phosphorus (%)": round(achieved_avp, 2),
            "Crude Fiber (%)": round(achieved_fiber, 2),
            "DEB (mEq/kg)": round(achieved_deb, 1),
        }

        tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
            "📋 Batch Sheet", "🧪 Nutrient Analysis", "💡 Shadow Pricing",
            "🏷️ Feed Tag Label", "📊 Compare Formulas", "🤖 Advisor (EN / اردو)"
        ])

        with tab1:
            active_df = df[df["Inclusion_Pct"] > 0.001][
                ["Ingredient", "Price_PKR", "Inclusion_Pct", "Batch_kg", "Cost_PKR", "ANF_Risk"]
            ].sort_values(by="Inclusion_Pct", ascending=False)
            active_df["Mixing_Section"] = np.where(active_df["Batch_kg"] >= 20, "Macro (Bin Add)", "Micro (Hand Add)")
            st.dataframe(active_df, use_container_width=True, hide_index=True)

            csv_data = active_df.to_csv(index=False).encode("utf-8")
            st.download_button("⬇️ Download Mill Batch Sheet (CSV)", csv_data, f"{formula_label}_batch.csv", "text/csv")

        with tab2:
            summary_nutrients = pd.DataFrame([
                ["AME (kcal/kg)", round(achieved_ame, 1), f"{spec['AME_min']} - {spec['AME_max']}", f"+{uplifts['AME']} enzyme"],
                ["Crude Protein (%)", round(achieved_cp, 2), f"{spec['CP_min']} - {spec['CP_max']}", "Includes protease" if use_protease else "0"],
                ["Dig. Lysine (%)", round(achieved_lys, 3), f">= {spec['Dig_Lys_min']}", f"+{uplifts['Lys']:.3f}"],
                ["Dig. Met+Cys : Lys", round(achieved_metcys / achieved_lys, 2), f">= {spec['MetCys_Lys_ratio']}", "Ideal ratio"],
                ["Dig. Threonine : Lys", round(achieved_thr / achieved_lys, 2), f">= {spec['Thr_Lys_ratio']}", "Ideal ratio"],
                ["Calcium (%)", round(achieved_ca, 2), "Linked to Ca:AvP", f"+{uplifts['Ca']:.2f}"],
                ["Available P (%)", round(achieved_avp, 2), f">= {spec['AvP_min']}", f"+{uplifts['AvP']:.2f}"],
                ["Ca : AvP Ratio", round(achieved_ca / achieved_avp, 2), f"{spec['Ca_AvP_min']} - {spec['Ca_AvP_max']}", "Balanced"],
                ["DEB (mEq/kg)", round(achieved_deb, 1), f"{spec['DEB_min']} - {spec['DEB_max']}", f"+{uplifts['DEB']:.1f}"],
                ["Crude Fat / EE (%)", round(achieved_fat, 2), "Reference", "-"],
                ["Crude Fiber (%)", round(achieved_fiber, 2), f"<= {spec['CF_max']}", "-"],
                ["Linoleic Acid (%)", round(achieved_linoleic, 2), f">= {spec['Linoleic_min']}", "-"],
                ["Dry Matter (%)", round(achieved_dm, 1), "Reference", "-"],
            ], columns=["Nutrient / Ratio", "Achieved Value", "Target Spec", "Enzyme Uplift"])
            st.dataframe(summary_nutrients, use_container_width=True, hide_index=True)

        with tab3:
            if user_role == "Nutritionist Mode (Full Access)":
                rejected = df[df["Inclusion_Pct"] <= 0.001][["Ingredient", "Price_PKR", "Shadow_Price_PKR"]].copy()
                rejected["Target_Entry_Price_PKR"] = np.round(rejected["Price_PKR"] - rejected["Shadow_Price_PKR"], 2)
                st.write("Rejected ingredients (0% inclusion) and the market price they must drop to before entering the mix:")
                st.dataframe(rejected, use_container_width=True, hide_index=True)
            else:
                st.info("Switch to **Nutritionist Mode** in the left sidebar to view Shadow Prices and Opportunity Costs.")

        with tab4:
            st.subheader("Printable Regulatory Feed Bag Tag")
            ing_list_descending = ", ".join(active_df["Ingredient"].tolist())
            feed_tag_text = f"""====================================================
COMMERCIAL POULTRY FEED — GUARANTEED ANALYSIS TAG
Formula: {formula_label} | Phase: {selected_phase}
Form: {feed_form} | Net Weight: {bag_weight_kg} kg
====================================================
Crude Protein (Min) .......... {achieved_cp:.2f} %
Crude Fat / EE (Min) ......... {achieved_fat:.2f} %
Crude Fiber (Max) ............ {achieved_fiber:.2f} %
Calcium (Min - Max) .......... {achieved_ca*0.95:.2f} % - {achieved_ca*1.05:.2f} %
Available Phosphorus (Min) ... {achieved_avp:.2f} %
Metabolizable Energy (AME) ... {achieved_ame:.0f} kcal/kg
----------------------------------------------------
INGREDIENTS (Descending Order of Inclusion):
{ing_list_descending}
===================================================="""
            st.code(feed_tag_text, language="text")
            st.download_button("⬇️ Download Feed Tag (.txt)", feed_tag_text.encode("utf-8"), f"{formula_label}_tag.txt", "text/plain")

        with tab5:
            st.subheader("Side-by-Side Formula Version Comparison")
            if len(st.session_state["saved_formulas"]) > 0:
                comp_df = pd.DataFrame(st.session_state["saved_formulas"])
                st.dataframe(comp_df, use_container_width=True)
                st.caption("Tip: Change the 'Formula Name / Version Tag' box above and click Formulate again to compare multiple versions side by side.")

        with tab6:
            st.subheader("Bilingual Nutrition & Mill Advisor (English / اردو)")
            anf_warnings = active_df[active_df["ANF_Risk"] != "None"]
            st.markdown("**English Summary:**")
            st.write(f"- Formula **{formula_label}** costs **PKR {cost_per_kg:,.2f}/kg** (**PKR {cost_per_bag:,.0f}** per {bag_weight_kg} kg bag).")
            if use_phytase:
                st.write("- **Phytase active:** Releasing 0.14% Available P and 0.15% Ca, lowering Di-Calcium Phosphate cost.")
            if len(anf_warnings) > 0:
                st.write(f"- **Quality Check:** Monitor anti-nutritional factors in: {', '.join(anf_warnings['Ingredient'].tolist())}.")

            st.markdown("**اردو خلاصہ (Urdu Summary):**")
            st.write(f"- اس فارمولے (**{formula_label}**) کی لاگت **{cost_per_kg:,.2f} روپے فی کلو** اور **{bag_weight_kg} کلو بوری کی قیمت {cost_per_bag:,.0f} روپے** ہے۔")
            if heat_stress:
                st.write("- **گرمی کا شیڈول فعال ہے:** شدید گرمی (>35°C) کے پیش نظر امینو ایسڈز اور الیکٹرولائٹس (DEB) کی مقدار بڑھا دی گئی ہے۔")
            st.write("- مکئی اور سویابین میل کی نمی (Moisture) اور افلاٹوکسن (Mycotoxin) کا لیب ٹیسٹ ضرور چیک کریں۔")

    else:
        st.error("❌ Infeasible Solution: No combination of ingredients can satisfy all constraints simultaneously.")
        st.info("Diagnosis (EN): Relax Max inclusion limits (e.g. Soybean Meal, Canola, or Oil) or widen AME/CP bounds.\n\nتشخیص (اردو): اجزاء کی زیادہ سے زیادہ حد (Max %) بڑھائیں یا انرجی/پروٹین کی حدود میں تھوڑی نرمی کریں۔")
