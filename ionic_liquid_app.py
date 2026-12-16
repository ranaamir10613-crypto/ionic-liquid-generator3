import json
import os
import subprocess
import sys

import joblib
import numpy as np
import pandas as pd
import streamlit as st


# ================================================================
# 1. CONFIGURATION
# ================================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

GENERATOR_SCRIPT = os.path.join(
    BASE_DIR,
    "generate_ionic_liquids.py"
)

CFM_DATA_DIR = os.path.join(
    BASE_DIR,
    "cfm_data"
)

RANGE_PATH = os.path.join(
    CFM_DATA_DIR,
    "cfm_property_ranges.json"
)

SCALER_PATH = os.path.join(
    CFM_DATA_DIR,
    "cfm_property_scaler.pkl"
)

DATA_PATH = os.path.join(
    CFM_DATA_DIR,
    "cfm_training_data.npz"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "generated_ionic_liquids"
)

OUTPUT_CSV = os.path.join(
    OUTPUT_DIR,
    "generated_ionic_liquids.csv"
)

LATENT_PATH = os.path.join(
    OUTPUT_DIR,
    "generated_latents.npy"
)

PYTHON_EXECUTABLE = sys.executable


# ================================================================
# 2. PROPERTY CONFIGURATION
# ================================================================

LOG_PROPERTIES = [
    "structured-viscosity",
    "electrical_conductivity",
    "equilibrium_pressure",
    "heat-capacity-1"
]

SMALL_FLOAT_PROPERTIES = [
    "Isobaric Coefficient"
]

PROPERTY_ORDER = [
    "structured-viscosity",
    "electrical_conductivity",
    "equilibrium_pressure",
    "equilibrium_temperature",
    "normal_melting_temperature",
    "IL-melting-point-1",
    "surface_tension",
    "heat-capacity-1",
    "Isobaric Coefficient",
    "heat_capacity_at_vapor_saturation_pressure",
    "specific density",
    "refractive_index",
    "thermal-conductivity-1",
    "speed_of_sound"
]


# ================================================================
# 3. STREAMLIT PAGE CONFIGURATION
# ================================================================

st.set_page_config(
    page_title="Conditional Ionic Liquid Generator",
    page_icon="🧪",
    layout="wide"
)

st.title("Conditional Ionic Liquid Generator")

st.write(
    "Generate new ionic liquids by specifying one or more "
    "desired physical and chemical properties."
)


# ================================================================
# 4. LOAD PROPERTY RANGES
# ================================================================

@st.cache_resource
def load_property_ranges(
    range_path: str,
    scaler_path: str,
    data_path: str,
) -> dict[str, tuple[float, float, float]]:
    ranges_map: dict[str, tuple[float, float, float]] = {}

    if os.path.isfile(range_path):
        with open(range_path, "r", encoding="utf-8") as f:
            raw_ranges = json.load(f)

        for prop_name, item in raw_ranges.items():
            if not isinstance(item, dict):
                continue

            lower_raw = item.get("min", item.get("minimum"))
            upper_raw = item.get("max", item.get("maximum"))
            default_raw = item.get(
                "default",
                item.get("median", item.get("mean"))
            )

            if lower_raw is None or upper_raw is None:
                continue

            lower = float(lower_raw)
            upper = float(upper_raw)
            default = (
                (lower + upper) / 2.0
                if default_raw is None
                else float(default_raw)
            )

            if np.isfinite(lower) and np.isfinite(upper) and lower < upper:
                if not np.isfinite(default):
                    default = (lower + upper) / 2.0
                default = min(max(default, lower), upper)
                ranges_map[prop_name] = (lower, upper, default)

        if ranges_map:
            return ranges_map

    if os.path.isfile(scaler_path) and os.path.isfile(data_path):
        scaler = joblib.load(scaler_path)
        with np.load(data_path) as data:
            if "train_conditions" not in data:
                raise KeyError("'train_conditions' key not found in cfm_training_data.npz")
            train_conditions = np.array(data["train_conditions"], copy=True)

        original_values = scaler.inverse_transform(train_conditions)
        for i, name in enumerate(PROPERTY_ORDER):
            if i >= original_values.shape[1]:
                continue
            vals = original_values[:, i]
            if name in LOG_PROPERTIES:
                vals = 10 ** vals
            vals = vals[np.isfinite(vals)]
            if len(vals) == 0:
                continue
            lower = float(np.percentile(vals, 1))
            upper = float(np.percentile(vals, 99))
            default = float(np.median(vals))
            if lower < upper:
                default = min(max(default, lower), upper)
                ranges_map[name] = (lower, upper, default)

        if ranges_map:
            return ranges_map

    raise FileNotFoundError(
        f"Could not load property ranges from {range_path} or {data_path}."
    )


try:
    property_ranges_map = load_property_ranges(
        RANGE_PATH,
        SCALER_PATH,
        DATA_PATH,
    )
    st.success("Property ranges loaded successfully.")
except Exception as e:
    st.error(f"Could not load property ranges: {e}")
    st.stop()


# ================================================================
# 5. PROPERTY CONDITION SLIDERS
# ================================================================

st.subheader("Property Conditions")

st.write(
    "Enable the properties you want to use as generation conditions. "
    "You can select one or multiple properties."
)

conditions = {}

columns = st.columns(2)

for i, property_name in enumerate(PROPERTY_ORDER):
    if property_name not in property_ranges_map:
        st.warning(f"No valid range found for {property_name}.")
        continue

    lower, upper, default = property_ranges_map[property_name]

    with columns[i % 2]:
        enabled = st.checkbox(
            f"Condition on {property_name}",
            value=(property_name == "equilibrium_temperature"),
            key=f"enable_{i}"
        )

        slider_arguments = {
            "min_value": lower,
            "max_value": upper,
            "value": min(max(default, lower), upper),
            "disabled": not enabled,
            "key": f"slider_{i}"
        }

        if property_name in LOG_PROPERTIES:
            slider_arguments["step"] = max((upper - lower) / 100000, 1e-12)
            slider_arguments["format"] = "%.2e"
        elif property_name in SMALL_FLOAT_PROPERTIES:
            slider_arguments["step"] = max((upper - lower) / 10000, 1e-12)
            slider_arguments["format"] = "%.2e"

        slider_value = st.slider(
            property_name,
            **slider_arguments
        )

        if enabled:
            conditions[property_name] = float(slider_value)


# ================================================================
# 6. GENERATION SETTINGS
# ================================================================

st.divider()

st.subheader("Generation Settings")

col1, col2, col3 = st.columns(3)

with col1:
    n_samples = st.number_input(
        "Number of ionic liquids",
        min_value=1,
        max_value=1000,
        value=100,
        step=10
    )

with col2:
    integration_steps = st.number_input(
        "Integration steps",
        min_value=10,
        max_value=300,
        value=100,
        step=10
    )

with col3:
    seed = st.number_input(
        "Random seed",
        min_value=0,
        max_value=999999,
        value=42,
        step=1
    )


# ================================================================
# 7. DISPLAY SELECTED CONDITIONS
# ================================================================

st.divider()

st.subheader("Selected Conditions")

if conditions:
    conditions_df = pd.DataFrame(
        list(conditions.items()),
        columns=[
            "Property",
            "Target Value"
        ]
    )

    st.dataframe(
        conditions_df,
        width="stretch",
        hide_index=True
    )
else:
    st.info("No properties selected. Please enable at least one property.")


# ================================================================
# 8. GENERATE IONIC LIQUIDS
# ================================================================

st.divider()

if st.button(
    "Generate Ionic Liquids",
    type="primary",
    width="stretch"
):
    if not conditions:
        st.error("Please enable at least one property condition.")
        st.stop()

    if not os.path.isfile(GENERATOR_SCRIPT):
        st.error(f"Generator script not found: {GENERATOR_SCRIPT}")
        st.stop()

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    for old_file in [OUTPUT_CSV, LATENT_PATH]:
        if os.path.isfile(old_file):
            os.remove(old_file)

    environment = os.environ.copy()
    environment["IL_CONDITIONS_JSON"] = json.dumps(conditions)
    environment["IL_N_SAMPLES"] = str(int(n_samples))
    environment["IL_INTEGRATION_STEPS"] = str(int(integration_steps))
    environment["IL_SEED"] = str(int(seed))
    environment["IL_OUTPUT_DIR"] = OUTPUT_DIR
    environment["IL_OUTPUT_CSV"] = OUTPUT_CSV
    environment["IL_OUTPUT_LATENTS"] = LATENT_PATH
    environment["PYTHONUNBUFFERED"] = "1"

    st.info("Generating new ionic liquids. Please wait...")

    with st.spinner("Running conditional generation..."):
        try:
            result = subprocess.run(
                [PYTHON_EXECUTABLE, GENERATOR_SCRIPT],
                cwd=BASE_DIR,
                env=environment,
                capture_output=True,
                text=True
            )

            if result.stdout:
                with st.expander("Generation output", expanded=True):
                    st.text(result.stdout)

            if result.returncode != 0:
                st.error("Generation failed. Check the error output below.")
                if result.stderr:
                    st.code(result.stderr)
                st.stop()

            if not os.path.isfile(OUTPUT_CSV):
                st.error("Generation finished, but the output CSV was not found.")
                if result.stderr:
                    st.code(result.stderr)
                st.stop()

            generated_df = pd.read_csv(OUTPUT_CSV)

            smiles_cols = [
                col for col in generated_df.columns
                if "smiles" in col.lower() or "selfies" in col.lower()
            ]
            if not smiles_cols:
                st.warning(
                    "The generated CSV does not contain SMILES or SELFIES columns. "
                    "Ensure your Veda generate_ionic_liquids.py is committed to GitHub "
                    "and writes SMILES/SELFIES columns to IL_OUTPUT_CSV."
                )

            st.success(
                f"Generation completed. "
                f"{len(generated_df)} ionic liquids generated."
            )

            st.subheader("Newly Generated Ionic Liquids")
            st.dataframe(
                generated_df,
                width="stretch",
                hide_index=True
            )

            csv_data = generated_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download Generated Ionic Liquids (CSV)",
                data=csv_data,
                file_name="generated_ionic_liquids.csv",
                mime="text/csv",
                width="stretch"
            )

            if os.path.isfile(LATENT_PATH):
                generated_latents = np.load(LATENT_PATH)
                st.subheader("Generated Latent Representations")
                st.write("Shape of generated latent vectors:")
                st.code(str(generated_latents.shape))
                st.write(
                    "Each generated ionic liquid has a "
                    "128-dimensional latent representation."
                )
            else:
                st.warning("Generated latent vector file was not found.")

        except Exception as e:
            st.error(f"An unexpected error occurred: {e}")
