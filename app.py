import io
import streamlit as st
import pandas as pd
import numpy as np
from scipy.optimize import linprog

st.set_page_config(page_title="Poultry Feed Formulation ERP & AI Advisor (PK)", layout="wide")

if "saved_formulas" not in st.session_state:
    st.session_state["saved_formulas"] = {}
if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = [
        {
            "role": "assistant",
            "content": "Assalam-o-Alaikum! I am your **Poultry Feed AI Nutrition Assistant**. Formulate a ration first or ask me anything about feed cost reduction, shadow prices, amino acids, heat stress, or enzymes in **English, Roman Urdu, or اردو**!"
        }
    ]
if "last_result" not in st.session_state:
    st.session_state["last_result"] = None

# ---------------------------------------------------------
# 1. DEFAULT BIRD GENETICS & REQUIREMENT PROFILES
# ---------------------------------------------------------
DEFAULT_PROFILES = pd.DataFrame([
    ["Broiler Pre-Starter (0-10d | Ross 308)", 2975, 3050, 22.5, 24.5, 1.28, 0.74, 0.65, 0.48, 1.95, 2.10, 220, 260, 4.0, 1.20],
    ["Broiler Starter (11-21d | Ross 308)",    3050, 3125, 21.0, 23.0, 1.18, 0.75, 0.66, 0.45, 1.95, 2.10, 220, 255, 4.5, 1.15],
    ["Broiler Grower (22-35d | Ross 308)",     3125, 3200, 19.5, 21.5, 1.08, 0.76, 0.67, 0.41, 1.95, 2.10, 215, 250, 5.0, 1.00],
    ["Broiler Finisher (36d+ | Ross 308)",     3200, 3275, 18.0, 20.0, 0.98, 0.77, 0.68, 0.38, 1.95, 2.10, 210, 250, 5.0, 1.00],
    ["Commercial Layer Peak (Hy-Line)",        2750, 2850, 16.5, 18.5, 0.78, 0.84, 0.70, 0.40, 8.50, 10.00,200, 250, 5.5, 1.50],
    ["Broiler Breeder Laying",                 2750, 2850, 15.0, 16.5, 0.65, 0.82, 0.70, 0.38, 7.50, 9.00, 200, 245, 6.0, 1.25],
    ["Japanese Quail (Grower/Layer)",          2850, 2950, 20.0, 23.0, 1.05, 0.76, 0.66, 0.45, 5.00, 6.50, 210, 250, 5.0, 1.10],
], columns=[
    "Phase", "AME_min", "AME_max", "CP_min", "CP_max", "Dig_Lys_min",
    "MetCys_Lys_ratio", "Thr_Lys_ratio", "AvP_min", "Ca_AvP_min", "Ca_AvP_max",
    "DEB_min", "DEB_max", "CF_max", "Linoleic_min"
])

# ---------------------------------------------------------
# 2. DEFAULT PAKISTANI INGREDIENT MASTER MATRIX
# ---------------------------------------------------------
DEFAULT_INGREDIENTS = pd.DataFrame([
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

def to_excel_bytes(df_to_export):
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df_to_export.to_excel(writer, index=False, sheet_name="Sheet1")
    return output.getvalue()
# ---------------------------------------------------------
# 3. SIDEBAR: ROLE, CUSTOM SPECS UPLOAD, ENVIRONMENT & ENZYMES
# ---------------------------------------------------------
st.sidebar.title("Control Panel")
user_role = st.sidebar.radio("User Mode", ["Nutritionist Mode (Full Access)", "Mill Operator / Farmer Mode"])

st.sidebar.header("1. Bird Requirements Sheet")
with st.sidebar.expander("Upload / Download Bird Specs (.xlsx/.csv)"):
    st.download_button(
        "Download Specs Template (.xlsx)",
        data=to_excel_bytes(DEFAULT_PROFILES),
        file_name="bird_requirements_template.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )
    uploaded_specs_file = st.file_uploader("Upload Custom Bird Specs", type=["xlsx", "csv"], key="specs_up")

if uploaded_specs_file is not None:
    try:
        profiles_df = pd.read_csv(uploaded_specs_file) if uploaded_specs_file.name.endswith(".csv") else pd.read_excel(uploaded_specs_file)
        st.sidebar.success("Custom Bird Specs Loaded!")
    except Exception as e:
        st.sidebar.error(f"Specs file error: {e}")
        profiles_df = DEFAULT_PROFILES.copy()
else:
    profiles_df = DEFAULT_PROFILES.copy()

selected_phase = st.sidebar.selectbox("Bird Type / Phase", profiles_df["Phase"].tolist())
feed_form = st.sidebar.selectbox("Feed Form", ["Pellet / Crumble", "Mash"])
heat_stress = st.sidebar.checkbox("Summer Heat Stress Mode (>35°C)", value=False)
batch_size_kg = st.sidebar.number_input("Mixer Batch Size (kg)", min_value=100, max_value=10000, value=1000, step=100)
bag_weight_kg = st.sidebar.number_input("Bag Weight (kg)", min_value=10, max_value=100, value=50, step=5)

spec = profiles_df[profiles_df["Phase"] == selected_phase].iloc[0].to_dict()
if heat_stress:
    spec["AME_min"] += 50
    spec["AME_max"] += 50
    spec["Dig_Lys_min"] = round(float(spec["Dig_Lys_min"]) * 1.04, 3)
    spec["DEB_min"] = max(float(spec["DEB_min"]), 240)
    spec["DEB_max"] = max(float(spec["DEB_max"]), 275)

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
# 4. MAIN HEADER, CUSTOM SHEETS UPLOADER & PREMIX BUILDER
# ---------------------------------------------------------
st.title("🐔 Poultry Feed Formulation ERP & AI Assistant")
st.caption("Linear Programming Solver | Upload Your Own Sheets (.xlsx/.csv) | Interactive AI Nutritionist (EN / اردو)")

with st.expander("📂 Upload / Download Your Own Sheets (Ingredient Matrix, Formula Sheet & Premix)", expanded=True):
    up_col1, up_col2, up_col3 = st.columns(3)

    with up_col1:
        st.markdown("**1. Ingredient & Price Sheet**")
        st.download_button(
            "⬇️ Download Matrix Template (.xlsx)",
            data=to_excel_bytes(DEFAULT_INGREDIENTS),
            file_name="ingredient_matrix_template.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )
        uploaded_ing_file = st.file_uploader("Upload Your Ingredient Sheet (.xlsx/.csv)", type=["xlsx", "csv"], key="ing_up")

    with up_col2:
        st.markdown("**2. Load Saved Formula Sheet**")
        uploaded_formula_file = st.file_uploader("Upload Previous Formula Sheet (.xlsx/.csv)", type=["xlsx", "csv"], key="form_up")
        if uploaded_formula_file is not None:
            try:
                loaded_f = pd.read_csv(uploaded_formula_file) if uploaded_formula_file.name.endswith(".csv") else pd.read_excel(uploaded_formula_file)
                st.success(f"Loaded '{uploaded_formula_file.name}' ({len(loaded_f)} rows)")
                st.dataframe(loaded_f, use_container_width=True, hide_index=True)
            except Exception as e:
                st.error(f"Could not read formula sheet: {e}")

    with up_col3:
        st.markdown("**3. Premix Sub-Formulator**")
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
            st.info(f"Premix Cost: **PKR {calculated_premix_cost:,.2f}/kg**")
        else:
            calculated_premix_cost = 650.0

if uploaded_ing_file is not None:
    try:
        base_ingredients = pd.read_csv(uploaded_ing_file) if uploaded_ing_file.name.endswith(".csv") else pd.read_excel(uploaded_ing_file)
        st.success(f"Loaded custom ingredient sheet: **{uploaded_ing_file.name}**")
    except Exception as e:
        st.error(f"Error reading ingredient sheet: {e}")
        base_ingredients = DEFAULT_INGREDIENTS.copy()
else:
    base_ingredients = DEFAULT_INGREDIENTS.copy()

st.subheader("Step 1: Live Ingredient Prices (PKR/kg), Inclusion Caps & Matrix")
if "Custom Premix Blend" in base_ingredients["Ingredient"].values:
    base_ingredients.loc[base_ingredients["Ingredient"] == "Custom Premix Blend", "Price_PKR"] = round(calculated_premix_cost, 2)

if user_role == "Mill Operator / Farmer Mode":
    st.info("Mill Operator Mode: Update today's market prices (PKR/kg) and max limits below.")
    edited_simple = st.data_editor(
        base_ingredients[["Ingredient", "Price_PKR", "Min_Pct", "Max_Pct"]],
        use_container_width=True, hide_index=True
    )
    base_ingredients[["Price_PKR", "Min_Pct", "Max_Pct"]] = edited_simple[["Price_PKR", "Min_Pct", "Max_Pct"]]
    df = base_ingredients
else:
    df = st.data_editor(base_ingredients, num_rows="dynamic", use_container_width=True)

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

    ame_uplift = (55 if nspase else 0) + (35 if protease else 0) + (20 if phytase else 0)
    avp_uplift = 0.14 if phytase else 0.0
    ca_uplift = 0.15 if phytase else 0.0
    na_uplift = 0.02 if phytase else 0.0
    lys_uplift = (0.025 if protease else 0.0) + (0.012 if phytase else 0.0)
    metcys_uplift = (0.020 if protease else 0.0) + (0.010 if phytase else 0.0)
    thr_uplift = (0.022 if protease else 0.0) + (0.012 if phytase else 0.0)
    deb_uplift = na_uplift * 434.98

    eff_ame = ing_df["AME"].values + ame_uplift
    eff_cp = ing_df["CP"].values + (0.65 if protease else 0.0)
    eff_lys = ing_df["Dig_Lys"].values + lys_uplift
    eff_metcys = ing_df["Dig_MetCys"].values + metcys_uplift
    eff_thr = ing_df["Dig_Thr"].values + thr_uplift
    eff_ca = ing_df["Ca"].values + ca_uplift
    eff_avp = ing_df["AvP"].values + avp_uplift
    eff_deb = ing_df["DEB_mEq"].values + deb_uplift

    A_ub.append(-eff_ame);    b_ub.append(-float(targets["AME_min"]))
    A_ub.append(eff_ame);     b_ub.append(float(targets["AME_max"]))
    A_ub.append(-eff_cp);     b_ub.append(-float(targets["CP_min"]))
    A_ub.append(eff_cp);      b_ub.append(float(targets["CP_max"]))
    A_ub.append(-eff_lys);    b_ub.append(-float(targets["Dig_Lys_min"]))
    A_ub.append(-eff_avp);    b_ub.append(-float(targets["AvP_min"]))
    A_ub.append(ing_df["Fiber"].values); b_ub.append(float(targets["CF_max"]))

    A_ub.append(float(targets["MetCys_Lys_ratio"]) * eff_lys - eff_metcys); b_ub.append(0.0)
    A_ub.append(float(targets["Thr_Lys_ratio"]) * eff_lys - eff_thr);       b_ub.append(0.0)

    A_ub.append(float(targets["Ca_AvP_min"]) * eff_avp - eff_ca); b_ub.append(0.0)
    A_ub.append(eff_ca - float(targets["Ca_AvP_max"]) * eff_avp); b_ub.append(0.0)

    A_ub.append(-eff_deb); b_ub.append(-float(targets["DEB_min"]))
    A_ub.append(eff_deb);  b_ub.append(float(targets["DEB_max"]))

    bounds = list(zip(ing_df["Min_Pct"].values / 100.0, ing_df["Max_Pct"].values / 100.0))
    res = linprog(c, A_ub=np.array(A_ub), b_ub=np.array(b_ub), A_eq=np.array(A_eq), b_eq=np.array(b_eq), bounds=bounds, method="highs")
    uplifts = {"AME": ame_uplift, "AvP": avp_uplift, "Ca": ca_uplift, "Lys": lys_uplift, "MetCys": metcys_uplift, "Thr": thr_uplift, "DEB": deb_uplift}
    return res, uplifts

# ---------------------------------------------------------
# 6. SOLVE & STORE ACTIVE FORMULA IN SESSION STATE
# ---------------------------------------------------------
formula_label = st.text_input("Formula Name / Version Tag", value=f"{selected_phase.split('(')[0].strip()} - v1")

if st.button("🚀 Formulate Least-Cost Ration", type="primary"):
    result, uplifts = solve_ration(df, spec, use_phytase, use_protease, use_nspase)

    if result.success:
        x = result.x
        res_df = df.copy()
        res_df["Inclusion_Pct"] = np.round(x * 100, 3)
        res_df["Batch_kg"] = np.round(x * batch_size_kg, 2)
        res_df["Cost_PKR"] = np.round(x * res_df["Price_PKR"], 2)
        res_df["Shadow_Price_PKR"] = np.round(result.lower.marginals, 2)

        cost_per_kg = result.fun
        cost_per_bag = cost_per_kg * bag_weight_kg
        cost_per_ton = cost_per_kg * 1000

        achieved_ame = np.sum(x * res_df["AME"]) + uplifts["AME"]
        achieved_cp = np.sum(x * res_df["CP"]) + (0.65 if use_protease else 0.0)
        achieved_lys = np.sum(x * res_df["Dig_Lys"]) + uplifts["Lys"]
        achieved_metcys = np.sum(x * res_df["Dig_MetCys"]) + uplifts["MetCys"]
        achieved_thr = np.sum(x * res_df["Dig_Thr"]) + uplifts["Thr"]
        achieved_ca = np.sum(x * res_df["Ca"]) + uplifts["Ca"]
        achieved_avp = np.sum(x * res_df["AvP"]) + uplifts["AvP"]
        achieved_deb = np.sum(x * res_df["DEB_mEq"]) + uplifts["DEB"]
        achieved_fat = np.sum(x * res_df["Fat"])
        achieved_fiber = np.sum(x * res_df["Fiber"])
        achieved_dm = np.sum(x * res_df["DM"])
        achieved_linoleic = np.sum(x * res_df["Linoleic"])

        st.session_state["last_result"] = {
            "success": True,
            "label": formula_label,
            "phase": selected_phase,
            "df": res_df,
            "uplifts": uplifts,
            "cost_per_kg": cost_per_kg,
            "cost_per_bag": cost_per_bag,
            "cost_per_ton": cost_per_ton,
            "bag_weight": bag_weight_kg,
            "batch_size": batch_size_kg,
            "nutrients": {
                "AME": achieved_ame, "CP": achieved_cp, "Lys": achieved_lys,
                "MetCys": achieved_metcys, "Thr": achieved_thr, "Ca": achieved_ca,
                "AvP": achieved_avp, "DEB": achieved_deb, "Fat": achieved_fat,
                "Fiber": achieved_fiber, "DM": achieved_dm, "Linoleic": achieved_linoleic
            }
        }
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
    else:
        st.session_state["last_result"] = {"success": False}


# ---------------------------------------------------------
# 7. OUTPUT TABS: BATCH SHEET, NUTRIENTS, SHADOW, TAG & COMPARE
# ---------------------------------------------------------
res_state = st.session_state["last_result"]

if res_state is not None:
    if res_state["success"]:
        res_df = res_state["df"]
        uplifts = res_state["uplifts"]
        nutr = res_state["nutrients"]
        cost_per_kg = res_state["cost_per_kg"]
        cost_per_bag = res_state["cost_per_bag"]
        cost_per_ton = res_state["cost_per_ton"]
        bag_wt = res_state["bag_weight"]
        lbl = res_state["label"]

        st.success(f"✅ Optimal Least-Cost Formula Active: **{lbl}**")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Cost per kg", f"PKR {cost_per_kg:,.2f}")
        m2.metric(f"Cost per {bag_wt} kg Bag", f"PKR {cost_per_bag:,.2f}")
        m3.metric("Cost per Metric Ton", f"PKR {cost_per_ton:,.0f}")
        m4.metric("Total Batch Weight", f"{res_df['Batch_kg'].sum():,.1f} kg")

        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "📋 Formula & Batch Sheet", "🧪 Nutrient Analysis", "💡 Shadow Pricing",
            "🏷️ Feed Tag Label", "📊 Compare Formulas"
        ])

        with tab1:
            active_df = res_df[res_df["Inclusion_Pct"] > 0.001][
                ["Ingredient", "Price_PKR", "Inclusion_Pct", "Batch_kg", "Cost_PKR", "ANF_Risk"]
            ].sort_values(by="Inclusion_Pct", ascending=False)
            active_df["Mixing_Section"] = np.where(active_df["Batch_kg"] >= 20, "Macro (Bin Add)", "Micro (Hand Add)")
            st.dataframe(active_df, use_container_width=True, hide_index=True)

            dl1, dl2 = st.columns(2)
            dl1.download_button(
                "⬇️ Download Formula Sheet (.xlsx)",
                data=to_excel_bytes(active_df),
                file_name=f"{lbl}_formula.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            )
            dl2.download_button(
                "⬇️ Download Batch Sheet (.csv)",
                data=active_df.to_csv(index=False).encode("utf-8"),
                file_name=f"{lbl}_batch.csv",
                mime="text/csv"
            )

        with tab2:
            summary_nutrients = pd.DataFrame([
                ["AME (kcal/kg)", round(nutr["AME"], 1), f"{spec['AME_min']} - {spec['AME_max']}", f"+{uplifts['AME']} enzyme"],
                ["Crude Protein (%)", round(nutr["CP"], 2), f"{spec['CP_min']} - {spec['CP_max']}", "Includes protease" if use_protease else "0"],
                ["Dig. Lysine (%)", round(nutr["Lys"], 3), f">= {spec['Dig_Lys_min']}", f"+{uplifts['Lys']:.3f}"],
                ["Dig. Met+Cys : Lys", round(nutr["MetCys"] / nutr["Lys"], 2), f">= {spec['MetCys_Lys_ratio']}", "Ideal ratio"],
                ["Dig. Threonine : Lys", round(nutr["Thr"] / nutr["Lys"], 2), f">= {spec['Thr_Lys_ratio']}", "Ideal ratio"],
                ["Calcium (%)", round(nutr["Ca"], 2), "Linked to Ca:AvP", f"+{uplifts['Ca']:.2f}"],
                ["Available P (%)", round(nutr["AvP"], 2), f">= {spec['AvP_min']}", f"+{uplifts['AvP']:.2f}"],
                ["Ca : AvP Ratio", round(nutr["Ca"] / nutr["AvP"], 2), f"{spec['Ca_AvP_min']} - {spec['Ca_AvP_max']}", "Balanced"],
                ["DEB (mEq/kg)", round(nutr["DEB"], 1), f"{spec['DEB_min']} - {spec['DEB_max']}", f"+{uplifts['DEB']:.1f}"],
                ["Crude Fat / EE (%)", round(nutr["Fat"], 2), "Reference", "-"],
                ["Crude Fiber (%)", round(nutr["Fiber"], 2), f"<= {spec['CF_max']}", "-"],
                ["Linoleic Acid (%)", round(nutr["Linoleic"], 2), f">= {spec['Linoleic_min']}", "-"],
                ["Dry Matter (%)", round(nutr["DM"], 1), "Reference", "-"],
            ], columns=["Nutrient / Ratio", "Achieved Value", "Target Spec", "Enzyme Uplift"])
            st.dataframe(summary_nutrients, use_container_width=True, hide_index=True)

        with tab3:
            rejected = res_df[res_df["Inclusion_Pct"] <= 0.001][["Ingredient", "Price_PKR", "Shadow_Price_PKR"]].copy()
            rejected["Target_Entry_Price_PKR"] = np.round(rejected["Price_PKR"] - rejected["Shadow_Price_PKR"], 2)
            st.write("Rejected ingredients (0% inclusion) and the market price they must drop to before entering the mix:")
            st.dataframe(rejected, use_container_width=True, hide_index=True)

        with tab4:
            ing_list_descending = ", ".join(active_df["Ingredient"].tolist())
            feed_tag_text = f"""====================================================
COMMERCIAL POULTRY FEED — GUARANTEED ANALYSIS TAG
Formula: {lbl} | Phase: {res_state['phase']}
Form: {feed_form} | Net Weight: {bag_wt} kg
====================================================
Crude Protein (Min) .......... {nutr['CP']:.2f} %
Crude Fat / EE (Min) ......... {nutr['Fat']:.2f} %
Crude Fiber (Max) ............ {nutr['Fiber']:.2f} %
Calcium (Min - Max) .......... {nutr['Ca']*0.95:.2f} % - {nutr['Ca']*1.05:.2f} %
Available Phosphorus (Min) ... {nutr['AvP']:.2f} %
Metabolizable Energy (AME) ... {nutr['AME']:.0f} kcal/kg
----------------------------------------------------
INGREDIENTS (Descending Order of Inclusion):
{ing_list_descending}
===================================================="""
            st.code(feed_tag_text, language="text")
            st.download_button("⬇️ Download Feed Tag (.txt)", feed_tag_text.encode("utf-8"), f"{lbl}_tag.txt", "text/plain")

        with tab5:
            if len(st.session_state["saved_formulas"]) > 0:
                st.dataframe(pd.DataFrame(st.session_state["saved_formulas"]), use_container_width=True)
                st.caption("Tip: Change the Formula Name above and click Formulate again to compare multiple versions side by side.")
    else:
        st.error("❌ Infeasible Solution: No combination of ingredients can satisfy all constraints simultaneously.")
# ---------------------------------------------------------
# 8. INTERACTIVE AI POULTRY NUTRITION CHAT ASSISTANT
# ---------------------------------------------------------
st.divider()
st.subheader("🤖 AI Poultry Nutrition Assistant (Ask Questions & Get Suggestions)")

def generate_ai_response(user_q, state):
    q = user_q.lower()
    if state is not None and state.get("success"):
        rdf = state["df"]
        active = rdf[rdf["Inclusion_Pct"] > 0.001].sort_values(by="Cost_PKR", ascending=False)
        rejected = rdf[rdf["Inclusion_Pct"] <= 0.001].copy()
        rejected["Entry_Price"] = rejected["Price_PKR"] - rejected["Shadow_Price_PKR"]
        top_cost_ing = active.iloc[0]
        best_alt = rejected.sort_values(by="Shadow_Price_PKR").iloc[0] if len(rejected) > 0 else None

        if any(w in q for w in ["cost", "cheap", "reduce", "kam", "sasta", "price", "qeemat", "suggest", "suggestion", "mashwara"]):
            msg = (
                f"**Cost-Reduction Suggestions for {state['label']} (Current: PKR {state['cost_per_kg']:.2f}/kg | PKR {state['cost_per_bag']:.0f}/bag):**\n\n"
                f"1. **Biggest Cost Driver:** `{top_cost_ing['Ingredient']}` at **{top_cost_ing['Inclusion_Pct']:.1f}%** adds **PKR {top_cost_ing['Cost_PKR']:.2f}/kg** to your formula.\n"
            )
            if best_alt is not None:
                msg += f"2. **Closest Alternative (Shadow Price):** `{best_alt['Ingredient']}` (currently PKR {best_alt['Price_PKR']:.0f}/kg) will enter the formula if its price drops to **PKR {best_alt['Entry_Price']:.2f}/kg**.\n"
            if not use_phytase:
                msg += "3. **Enzyme Tip:** Turn ON **Phytase (1000 FTU)** in the left sidebar to release 0.14% Available Phosphorus and cut expensive Di-Calcium Phosphate.\n"
            else:
                msg += "3. **Enzyme Check:** Phytase is already saving DCP cost; consider testing **Protease** or **NSPase** if Soybean Meal or Wheat Bran prices rise.\n"
            msg += f"\n**اردو مشورہ:** اس فارمولے میں سب سے زیادہ خرچ **{top_cost_ing['Ingredient']}** کا ہے۔ لاگت کم کرنے کے لیے اس کا متبادل چیک کریں یا انزائمز (Phytase/Protease) استعمال کریں۔"
            return msg

        if any(w in q for w in ["shadow", "reject", "excluded", "kyun nahi", "why not", "0%"]):
            if best_alt is not None:
                lines = [f"- **{r['Ingredient']}**: Current PKR {r['Price_PKR']:.0f}/kg -> Needs to drop by **PKR {r['Shadow_Price_PKR']:.2f}** (to **PKR {r['Entry_Price']:.2f}/kg**)" for _, r in rejected.head(5).iterrows()]
                return "**Why Certain Ingredients Are at 0% (Shadow Price Analysis):**\n\n" + "\n".join(lines)
            return "All listed ingredients are currently included in your formula!"

        if any(w in q for w in ["heat", "summer", "garmi", "deb", "electrolyte", "panting"]):
            return (
                f"**Heat Stress & Electrolyte Advice (Current DEB: {state['nutrients']['DEB']:.1f} mEq/kg):**\n"
                "- During Pakistani summer (>35°C), keep **DEB between 240–275 mEq/kg** using Sodium Bicarbonate (`Meetha Soda`) instead of extra NaCl.\n"
                "- Turn ON **Summer Heat Stress Mode** in the sidebar to automatically boost Digestible Lysine (+4%) and AME (+50 kcal/kg) to compensate for lower feed intake.\n"
                "- **اردو:** گرمیوں میں فیڈ انٹیک کم ہونے کی وجہ سے امائنو ایسڈز اور میٹھا سوڈا (DEB 240-275) بڑھانا ضروری ہے۔"
            )

        if any(w in q for w in ["anf", "toxin", "quality", "safe", "fiber", "canola", "rapeseed", "fish"]):
            anfs = active[active["ANF_Risk"] != "None"]
            risks = "\n".join([f"- **{r['Ingredient']}** ({r['Inclusion_Pct']:.1f}%): Monitor `{r['ANF_Risk']}`" for _, r in anfs.iterrows()])
            return f"**Quality & Anti-Nutritional Factor (ANF) Audit:**\n\n{risks}\n\n- Always include a reliable **Toxin Binder** in your premix when Maize or Rice Tota moisture exceeds 13%."

        return (
            f"**Active Formula Overview ({state['label']}):**\n"
            f"- **Cost:** PKR {state['cost_per_kg']:.2f}/kg (**PKR {state['cost_per_bag']:.0f}** per {state['bag_weight']} kg bag)\n"
            f"- **Energy & Protein:** {state['nutrients']['AME']:.0f} kcal/kg AME | {state['nutrients']['CP']:.2f}% CP | {state['nutrients']['Lys']:.3f}% Dig. Lysine\n"
            f"- **Minerals & DEB:** Ca:AvP = {state['nutrients']['Ca']/state['nutrients']['AvP']:.2f} | DEB = {state['nutrients']['DEB']:.1f} mEq/kg\n\n"
            "Ask me specifically about **cost reduction suggestions**, **shadow prices / rejected ingredients**, **heat stress (garmi)**, or **ANF quality checks**!"
        )
    else:
        return "Please click **🚀 Formulate Least-Cost Ration** above first! Once a formula is calculated, I can analyze your exact costs, shadow prices, and nutrient ratios—or ask me about **heat stress**, **enzymes**, or **uploading Excel sheets**."

for msg in st.session_state["chat_history"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

user_prompt = st.chat_input("Ask AI Nutritionist (e.g., 'Give cost-saving suggestions', 'Why is Fish Meal 0%?', 'Garmi mein kya change karein?')...")
if user_prompt:
    st.session_state["chat_history"].append({"role": "user", "content": user_prompt})
    with st.chat_message("user"):
        st.markdown(user_prompt)

    reply_text = generate_ai_response(user_prompt, st.session_state["last_result"])
    st.session_state["chat_history"].append({"role": "assistant", "content": reply_text})
    with st.chat_message("assistant"):
        st.markdown(reply_text)
