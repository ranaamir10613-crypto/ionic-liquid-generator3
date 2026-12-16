
import os
import ast
import pickle
import random
import numpy as np
import pandas as pd
import joblib
import torch
import torch.nn as nn
import selfies as sf
import math
from rdkit import Chem
import json

# ================================================================
# 1. CONFIGURATION
# ================================================================

BASE_DIR = "/home/rana/Pair_Latent_Phase"

CFM_CHECKPOINT_PATH = os.path.join(
    BASE_DIR,
    "cfm_partial_conditioning_output",
    "best_cfm_partial_conditioned_model.pt"
)

PAIR_CHECKPOINT_PATH = os.path.join(
    BASE_DIR,
    "pair_latent_full",
    "pair_latent_v3_2_final.pt"
)

SCALER_PATH = os.path.join(
    BASE_DIR,
    "cfm_data",
    "cfm_property_scaler.pkl"
)

PROPERTY_CONFIG_PATH = os.path.join(
    BASE_DIR,
    "cfm_data",
    "cfm_property_config.pkl"
)

DECODER_SOURCE_PATH = os.path.join(
    BASE_DIR,
    "evaluate_partial_cfm_latent_decoding.py"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "generated_ionic_liquids"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

OUTPUT_CSV = os.path.join(
    OUTPUT_DIR,
    "generated_ionic_liquids.csv"
)


# ================================================================
# USER SETTINGS
# ================================================================

CONDITIONS = json.loads(
    os.environ.get(
        "IL_CONDITIONS_JSON",
        '{"equilibrium_temperature": 300.0}'
    )
)

N_SAMPLES = int(os.environ.get("IL_N_SAMPLES", "100"))

INTEGRATION_STEPS = int(
    os.environ.get("IL_INTEGRATION_STEPS", "100")
)

BATCH_SIZE = 32

SEED = int(os.environ.get("IL_SEED", "42"))



MAX_SELFIES_LEN = 256

LATENT_DIM = 128

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# ================================================================
# 2. PROPERTY CONFIGURATION
# ================================================================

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

PROPERTY_TO_INDEX = {
    name: i
    for i, name in enumerate(PROPERTY_ORDER)
}


# ================================================================
# 3. REPRODUCIBILITY
# ================================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

torch.set_num_threads(4)

print("=" * 70)
print("CONDITIONAL IONIC LIQUID GENERATION")
print("=" * 70)

print("Device:", DEVICE)
print("Number of samples:", N_SAMPLES)
print("Integration steps:", INTEGRATION_STEPS)
print("Conditions:", CONDITIONS)


# ================================================================
# 4. LOAD PROPERTY SCALER
# ================================================================

print("\nLoading property scaler...")

scaler = joblib.load(SCALER_PATH)

with open(PROPERTY_CONFIG_PATH, "rb") as f:
    property_config = pickle.load(f)

saved_property_order = property_config["property_columns"]

if saved_property_order != PROPERTY_ORDER:
    raise ValueError(
        "Property order does not match saved CFM configuration."
    )

saved_log_properties = property_config["log_properties"]

if saved_log_properties != LOG_PROPERTIES:
    raise ValueError(
        "Log-property configuration mismatch."
    )

if scaler.n_features_in_ != 14:
    raise ValueError(
        "Expected a 14-feature StandardScaler."
    )

print("Property scaler loaded successfully.")


# ================================================================
# 5. PREPARE USER CONDITIONS
# ================================================================

if not CONDITIONS:
    raise ValueError(
        "Please specify at least one property in CONDITIONS."
    )

unknown_properties = [
    name for name in CONDITIONS
    if name not in PROPERTY_TO_INDEX
]

if unknown_properties:
    raise ValueError(
        f"Unknown property names: {unknown_properties}"
    )

# Start with the scaler's training means.
# This produces standardized zero for unspecified properties.

transformed_values = scaler.mean_.copy().astype(np.float64)

condition_mask_np = np.zeros(
    14,
    dtype=np.float32
)

for name, value in CONDITIONS.items():

    value = float(value)

    idx = PROPERTY_TO_INDEX[name]

    if name in LOG_PROPERTIES:

        if value <= 0:
            raise ValueError(
                f"{name} must be positive for log10 transformation."
            )

        value = np.log10(value)

    transformed_values[idx] = value

    condition_mask_np[idx] = 1.0


# Apply the exact saved StandardScaler.

standardized_conditions = scaler.transform(
    transformed_values.reshape(1, -1)
).astype(np.float32)

# Repeat conditions for all generated samples.

conditions_np = np.repeat(
    standardized_conditions,
    N_SAMPLES,
    axis=0
)

condition_mask_np = np.repeat(
    condition_mask_np.reshape(1, -1),
    N_SAMPLES,
    axis=0
)

print("\nCondition mask:")
print(condition_mask_np[0])

print("\nStandardized conditions:")
print(conditions_np[0])


# ================================================================
# 6. CFM MODEL ARCHITECTURE
# ================================================================

class SinusoidalTimeEmbedding(nn.Module):

    def __init__(self, embedding_dim):

        super().__init__()

        self.embedding_dim = embedding_dim

    def forward(self, t):

        half_dim = self.embedding_dim // 2

        frequencies = torch.exp(
            -np.log(10000.0)
            * torch.arange(
                half_dim,
                device=t.device,
                dtype=t.dtype
            )
            / max(half_dim - 1, 1)
        )

        angles = (
            2.0 * np.pi
            * t.unsqueeze(1)
            * frequencies.unsqueeze(0)
        )

        return torch.cat(
            [
                torch.sin(angles),
                torch.cos(angles)
            ],
            dim=1
        )


class ResidualBlock(nn.Module):

    def __init__(self, hidden_dim, dropout=0.1):

        super().__init__()

        self.block = nn.Sequential(

            nn.LayerNorm(hidden_dim),

            nn.Linear(
                hidden_dim,
                hidden_dim
            ),

            nn.SiLU(),

            nn.Dropout(dropout),

            nn.Linear(
                hidden_dim,
                hidden_dim
            )
        )

    def forward(self, x):

        return (
            x + self.block(x)
        ) / np.sqrt(2.0)


class ConditionalFlowMatching(nn.Module):

    def __init__(
        self,
        latent_dim=128,
        condition_dim=14,
        mask_dim=14,
        time_embed_dim=32,
        hidden_dim=512,
        num_res_blocks=4,
        dropout=0.1
    ):

        super().__init__()

        self.latent_dim = latent_dim
        self.condition_dim = condition_dim
        self.mask_dim = mask_dim

        self.time_embedding = SinusoidalTimeEmbedding(
            time_embed_dim
        )

        input_dim = (
            latent_dim
            + condition_dim
            + mask_dim
            + time_embed_dim
        )

        self.input_layer = nn.Sequential(

            nn.Linear(
                input_dim,
                hidden_dim
            ),

            nn.LayerNorm(hidden_dim),

            nn.SiLU()
        )

        self.residual_blocks = nn.Sequential(

            *[
                ResidualBlock(
                    hidden_dim,
                    dropout
                )
                for _ in range(num_res_blocks)
            ]

        )

        self.output_layer = nn.Sequential(

            nn.LayerNorm(hidden_dim),

            nn.Linear(
                hidden_dim,
                hidden_dim
            ),

            nn.SiLU(),

            nn.Linear(
                hidden_dim,
                latent_dim
            )
        )

    def forward(
        self,
        x_t,
        t,
        conditions,
        condition_mask
    ):

        masked_conditions = (
            conditions * condition_mask
        )

        time_emb = self.time_embedding(t)

        combined = torch.cat(
            [
                x_t,
                masked_conditions,
                condition_mask,
                time_emb
            ],
            dim=1
        )

        hidden = self.input_layer(combined)

        hidden = self.residual_blocks(hidden)

        return self.output_layer(hidden)


# ================================================================
# 7. LOAD TRAINED CFM
# ================================================================

print("\nLoading trained CFM checkpoint...")

cfm_checkpoint = torch.load(
    CFM_CHECKPOINT_PATH,
    map_location="cpu",
    weights_only=False
)

cfm_config = cfm_checkpoint.get(
    "model_config",
    {}
)

cfm_model = ConditionalFlowMatching(
    latent_dim=cfm_config.get("latent_dim", 128),
    condition_dim=cfm_config.get("condition_dim", 14),
    mask_dim=cfm_config.get("mask_dim", 14),
    time_embed_dim=cfm_config.get("time_embed_dim", 32),
    hidden_dim=cfm_config.get("hidden_dim", 512),
    num_res_blocks=cfm_config.get("num_res_blocks", 4),
    dropout=cfm_config.get("dropout", 0.1)
)

cfm_model.load_state_dict(
    cfm_checkpoint["model_state_dict"],
    strict=True
)

cfm_model = cfm_model.to(DEVICE)

cfm_model.eval()

print("CFM checkpoint loaded successfully.")


# ================================================================
# 8. GENERATE LATENT VECTORS USING EULER INTEGRATION
# ================================================================

@torch.inference_mode()
def generate_latents(
    model,
    conditions,
    masks,
    n_samples,
    integration_steps
):

    x = torch.randn(
        n_samples,
        LATENT_DIM,
        device=DEVICE
    )

    conditions = torch.tensor(
        conditions,
        dtype=torch.float32,
        device=DEVICE
    )

    masks = torch.tensor(
        masks,
        dtype=torch.float32,
        device=DEVICE
    )

    dt = 1.0 / integration_steps

    for step in range(integration_steps):

        t_value = step / integration_steps

        t = torch.full(
            (n_samples,),
            t_value,
            dtype=torch.float32,
            device=DEVICE
        )

        velocity = model(
            x,
            t,
            conditions,
            masks
        )

        x = x + dt * velocity

    return x


print("\nGenerating conditional latent vectors...")

generated_latents = generate_latents(
    cfm_model,
    conditions_np,
    condition_mask_np,
    N_SAMPLES,
    INTEGRATION_STEPS
)

generated_latents = generated_latents.cpu().numpy()
np.save(
    os.path.join(OUTPUT_DIR, "generated_latents.npy"),
    generated_latents
)

print(
    "Generated latent vectors saved:",
    generated_latents.shape
)



# ================================================================
# 9. LOAD EXACT PAIR-LATENT DECODER DEFINITIONS
# ================================================================

# We extract the tested class and decoder definitions from the
# evaluation script without executing its top-level evaluation code.

print("\nLoading PAIR-Latent decoder definitions...")

with open(DECODER_SOURCE_PATH, "r", encoding="utf-8") as f:
    decoder_source = f.read()

parsed_source = ast.parse(decoder_source)

class_nodes = [
    node
    for node in parsed_source.body
    if isinstance(node, ast.ClassDef)
]

required_functions = {
    "decode_component",
    "ids_to_selfies",
    "selfies_to_smiles",
    "calculate_formal_charge",
    "decode_batch"
}

function_nodes = [
    node
    for node in parsed_source.body
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    and node.name in required_functions
]

found_functions = {
    node.name for node in function_nodes
}

missing_functions = required_functions - found_functions

if missing_functions:
    raise RuntimeError(
        "Missing decoder functions in source file: "
        + str(missing_functions)
    )

decoder_nodes = class_nodes + function_nodes

decoder_module = ast.Module(
    body=decoder_nodes,
    type_ignores=[]
)

exec(
    compile(
        decoder_module,
        DECODER_SOURCE_PATH,
        "exec"
    ),
    globals()
)

print("Decoder definitions loaded successfully.")


# ================================================================
# 10. LOAD PAIR-LATENT CHECKPOINT
# ================================================================

print("\nLoading PAIR-Latent checkpoint...")

pair_checkpoint = torch.load(
    PAIR_CHECKPOINT_PATH,
    map_location="cpu",
    weights_only=False
)

vocab = pair_checkpoint["vocab"]

if isinstance(vocab, dict):
    token_to_id = vocab
    id_to_token = {
        value: key
        for key, value in vocab.items()
    }
else:
    token_to_id = {
        token: i
        for i, token in enumerate(vocab)
    }

    id_to_token = {
        i: token
        for i, token in enumerate(vocab)
    }

PAD_ID = token_to_id["<PAD>"]
UNK_ID = token_to_id["<UNK>"]
BOS_ID = token_to_id["<BOS>"]
EOS_ID = token_to_id["<EOS>"]

LATENT_DIM = int(
    pair_checkpoint["latent_dim"]
)

if LATENT_DIM != 128:
    raise ValueError(
        "PAIR-Latent latent dimension is not 128."
    )

N_HEADS = int(
    pair_checkpoint.get("n_heads", 4)
)

ENCODER_LAYERS = int(
    pair_checkpoint.get("encoder_layers", 2)
)

FF_DIM = int(
    pair_checkpoint.get("ff_dim", 256)
)

DROPOUT = float(
    pair_checkpoint.get("dropout", 0.1)
)

model = PairLatentVAE(

    vocab_size=len(vocab),

    chemical_dim=int(
        pair_checkpoint["chemical_dim"]
    ),

    charge_dim=int(
        pair_checkpoint["charge_dim"]
    ),

    d_model=int(
        pair_checkpoint["d_model"]
    ),

    n_heads=N_HEADS,

    encoder_layers=ENCODER_LAYERS,

    ff_dim=FF_DIM,

    latent_dim=LATENT_DIM,

    dropout=DROPOUT,

    num_properties=14
)

model.load_state_dict(
    pair_checkpoint["model_state_dict"],
    strict=True
)

model = model.to(DEVICE)

model.eval()

print("PAIR-Latent checkpoint loaded successfully.")


# ================================================================
# 11. DECODE GENERATED LATENTS
# ================================================================

all_results = []

print("\nDecoding generated latent vectors...")

for start in range(
    0,
    len(generated_latents),
    BATCH_SIZE
):

    batch = generated_latents[
        start:start + BATCH_SIZE
    ]

    batch_tensor = torch.tensor(
        batch,
        dtype=torch.float32,
        device=DEVICE
    )

    with torch.inference_mode():

        batch_results = decode_batch(
            batch_tensor
        )

    for i, result in enumerate(batch_results):

        result["sample_index"] = start + i

        result["latent_norm"] = float(
            np.linalg.norm(batch[i])
        )

        for property_name in CONDITIONS:

            result[
                "requested_" + property_name
            ] = float(
                CONDITIONS[property_name]
            )

        all_results.append(result)

    print(
        f"Decoded {min(start + BATCH_SIZE, N_SAMPLES)}"
        f" / {N_SAMPLES}"
    )


# ================================================================
# 12. SAVE RESULTS
# ================================================================

results_df = pd.DataFrame(all_results)

# Ensure the final cation.anion representation is explicit.

results_df["cation_anion_smiles"] = (
    results_df["cation_smiles"].fillna("")
    + "."
    + results_df["anion_smiles"].fillna("")
)

results_df.loc[
    ~results_df["pair_valid"],
    "cation_anion_smiles"
] = None

results_df.to_csv(
    OUTPUT_CSV,
    index=False
)


# ================================================================
# 13. SUMMARY
# ================================================================

total = len(results_df)

valid_pairs = int(
    results_df["pair_valid"].sum()
)

correct_charges = int(
    results_df["charge_signs_correct"].sum()
)

unique_pairs = results_df.loc[
    results_df["pair_valid"],
    "cation_anion_smiles"
].nunique()

print("\n" + "=" * 70)
print("GENERATION COMPLETED")
print("=" * 70)

print("Total generated:", total)

print(
    "Valid cation-anion pairs:",
    valid_pairs,
    f"({100 * valid_pairs / max(total, 1):.2f}%)"
)

print(
    "Correct charge signs:",
    correct_charges,
    f"({100 * correct_charges / max(total, 1):.2f}%)"
)

print("Unique valid pairs:", unique_pairs)

print("\nOutput file:")
print(OUTPUT_CSV)

print("\nFirst generated candidates:")

print(
    results_df[
        [
            "cation_smiles",
            "anion_smiles",
            "cation_anion_smiles",
            "pair_valid",
            "charge_signs_correct"
        ]
    ].head(10).to_string(index=False)
)

print("\nGeneration finished successfully.")
