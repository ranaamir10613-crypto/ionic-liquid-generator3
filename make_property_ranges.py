
import json
import numpy as np
import joblib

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

LOG_PROPERTIES = [
    "structured-viscosity",
    "electrical_conductivity",
    "equilibrium_pressure",
    "heat-capacity-1"
]

data = np.load("cfm_data/cfm_training_data.npz")

scaler = joblib.load(
    "cfm_data/cfm_property_scaler.pkl"
)

conditions = data["train_conditions"]

values = scaler.inverse_transform(conditions)

for i, name in enumerate(PROPERTY_ORDER):
    if name in LOG_PROPERTIES:
        values[:, i] = 10 ** values[:, i]

ranges = {}

for i, name in enumerate(PROPERTY_ORDER):

    column = values[:, i]
    column = column[np.isfinite(column)]

    ranges[name] = {
        "min": float(np.percentile(column, 1)),
        "max": float(np.percentile(column, 99)),
        "default": float(np.median(column))
    }

with open(
    "cfm_data/cfm_property_ranges.json", "w"
) as f:
    json.dump(ranges, f, indent=4)

print("Property ranges created successfully.")
