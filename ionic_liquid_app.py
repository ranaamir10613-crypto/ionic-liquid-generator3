
import os
import sys
import json
import subprocess

import numpy as np
import pandas as pd
import streamlit as st


# ================================================================
# 1. CONFIGURATION
# ================================================================

BASE_DIR = os.path.dirname(os.path.realpath(__file__))

CFM_DATA_DIR = os.path.join(
    BASE_DIR,
    "cfm_data"
)

GENERATOR_SCRIPT = os.path.join(
    BASE_DIR,
    "generate_ionic_liquids.py"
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

RANGE_PATH = os.path.join(
    CFM_DATA_DIR,
    "cfm_property_ranges.json"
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
def load_resources():

    with open(RANGE_PATH, "r") as f:
        property_ranges = json.load(f)

    return property_ranges


try:

    training_values = load_resources()

    st.success(
        "Property ranges loaded successfully."
    )

except Exception as e:

    st.error(
        f"Could not load property ranges: {e}"
    )

    st.stop()


# ================================================================
# 5. PROPERTY CONDITION SLIDERS
# ================================================================

st.subheader("Property Conditions")

st.write(
    "Enable the properties you want to use as generation "
    "conditions. You can select one or multiple properties."
)

conditions = {}

columns = st.columns(2)

for i, property_name in enumerate(PROPERTY_ORDER):

    if property_name not in training_values:

        st.warning(
            f"Property range not found for {property_name}."
        )

        continue

    property_data = training_values[property_name]

    # ------------------------------------------------------------
    # Read minimum value
    # ------------------------------------------------------------

    lower_value = property_data.get(
        "min",
        property_data.get("minimum")
    )

    # ------------------------------------------------------------
    # Read maximum value
    # ------------------------------------------------------------

    upper_value = property_data.get(
        "max",
        property_data.get("maximum")
    )

    if lower_value is None or upper_value is None:

        st.warning(
            f"Minimum or maximum range is missing for "
            f"{property_name}."
        )

        continue

    lower = float(lower_value)
    upper = float(upper_value)

    # ------------------------------------------------------------
    # Read default value
    # ------------------------------------------------------------

    default_value = property_data.get(
        "median",
        property_data.get("mean")
    )

    if default_value is None:

        default = (lower + upper) / 2

    else:

        default = float(default_value)

    if not np.isfinite(lower) or not np.isfinite(upper):

        st.warning(
            f"Invalid numerical range for {property_name}."
        )

        continue

    if not lower < upper:

        st.warning(
            f"Invalid range for {property_name}."
        )

        continue

    default = min(
        max(default, lower),
        upper
    )

    # ------------------------------------------------------------
    # Property checkbox and slider
    # ------------------------------------------------------------

    with columns[i % 2]:

        enabled = st.checkbox(
            f"Condition on {property_name}",
            value=(
                property_name == "equilibrium_temperature"
            ),
            key=f"enable_{i}"
        )

        slider_arguments = {

            "min_value": lower,

            "max_value": upper,

            "value": default,

            "disabled": not enabled,

            "key": f"slider_{i}"
        }

        if property_name in LOG_PROPERTIES:

            slider_arguments["step"] = (
                upper - lower
            ) / 100000

            slider_arguments["format"] = "%.2e"

        elif property_name == "Isobaric Coefficient":

            slider_arguments["step"] = (
                upper - lower
            ) / 100000

            slider_arguments["format"] = "%.2e"

        slider_value = st.slider(
            property_name,
            **slider_arguments
        )

        if enabled:

            conditions[property_name] = float(
                slider_value
            )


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

    st.info(
        "No properties selected. Please enable at least one property."
    )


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

        st.error(
            "Please enable at least one property condition."
        )

        st.stop()

    if not os.path.isfile(GENERATOR_SCRIPT):

        st.error(
            "Generation engine not found: "
            f"{GENERATOR_SCRIPT}"
        )

        st.stop()

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    # Remove previous outputs.
    for output_file in [
        OUTPUT_CSV,
        LATENT_PATH
    ]:

        if os.path.exists(output_file):

            os.remove(output_file)

    # ------------------------------------------------------------
    # Pass selected conditions to generation engine
    # ------------------------------------------------------------

    environment = os.environ.copy()

    environment["IL_CONDITIONS_JSON"] = json.dumps(
        conditions
    )

    environment["IL_N_SAMPLES"] = str(
        int(n_samples)
    )

    environment["IL_INTEGRATION_STEPS"] = str(
        int(integration_steps)
    )

    environment["IL_SEED"] = str(
        int(seed)
    )

    st.info(
        "Generating new ionic liquids. Please wait..."
    )

    with st.spinner(
        "Running conditional generation..."
    ):

        try:

            result = subprocess.run(

                [
                    PYTHON_EXECUTABLE,
                    GENERATOR_SCRIPT
                ],

                cwd=BASE_DIR,

                env=environment,

                capture_output=True,

                text=True,

                timeout=3600
            )

            # ----------------------------------------------------
            # Check generation errors
            # ----------------------------------------------------

            if result.returncode != 0:

                st.error(
                    "Generation failed. Error output:"
                )

                if result.stderr:

                    st.code(result.stderr)

                st.stop()

            # ----------------------------------------------------
            # Load generated CSV
            # ----------------------------------------------------

            if not os.path.exists(OUTPUT_CSV):

                st.error(
                    "Generation finished, but the output CSV "
                    "was not found."
                )

                if result.stderr:

                    st.code(result.stderr)

                st.stop()

            generated_df = pd.read_csv(
                OUTPUT_CSV
            )

            st.success(
                f"Generation completed. "
                f"{len(generated_df)} ionic liquids generated."
            )

            # ----------------------------------------------------
            # Display generated ionic liquids
            # ----------------------------------------------------

            st.subheader(
                "Newly Generated Ionic Liquids"
            )

            st.dataframe(
                generated_df,
                width="stretch",
                hide_index=True
            )

            # ----------------------------------------------------
            # Download generated CSV
            # ----------------------------------------------------

            csv_data = generated_df.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(

                label="Download Generated Ionic Liquids (CSV)",

                data=csv_data,

                file_name="generated_ionic_liquids.csv",

                mime="text/csv",

                width="stretch"
            )

            # ----------------------------------------------------
            # Display generated latent vectors
            # ----------------------------------------------------

            if os.path.exists(LATENT_PATH):

                generated_latents = np.load(
                    LATENT_PATH
                )

                st.subheader(
                    "Generated Latent Representations"
                )

                st.write(
                    "Shape of generated latent vectors:"
                )

                st.code(
                    str(generated_latents.shape)
                )

                st.write(
                    "Each generated ionic liquid has a "
                    "128-dimensional latent representation."
                )

            else:

                st.warning(
                    "Generated latent vector file was not found."
                )

        except subprocess.TimeoutExpired:

            st.error(
                "Generation exceeded the one-hour execution limit."
            )

        except Exception as e:

            st.error(
                f"An unexpected error occurred: {e}"
            )
