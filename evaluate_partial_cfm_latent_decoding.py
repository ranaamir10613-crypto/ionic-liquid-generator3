import os
import json
import math
import random
import warnings

import numpy as np
import pandas as pd

import torch
import torch.nn as nn

import selfies as sf

from rdkit import Chem
from tqdm.auto import tqdm


# ================================================================
# 1. CONFIGURATION
# ================================================================

BASE_DIR = "/home/rana/Pair_Latent_Phase"

CHECKPOINT_PATH = os.path.join(
    BASE_DIR,
    "pair_latent_full",
    "pair_latent_v3_2_final.pt"
)

LATENT_ARCHIVE_PATH = os.path.join(
    BASE_DIR,
    "pair_latent_full",
    "latent_representations.npz"
)

GENERATED_LATENTS_PATH = os.path.join(
    BASE_DIR,
    "cfm_partial_conditioning_evaluation",
    "generated_partial_conditioning_results.npz"
)

SOURCE_CSV = os.path.join(
    BASE_DIR,
    "expanded_ILs_predicted (1).csv"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "cfm_partial_conditioning_evaluation",
    "partial_cfm_latent_decoding"
)

SEED = 42

BATCH_SIZE = 32

MAX_SELFIES_LEN = 256

REAL_TEST_BASELINE_SIZE = 1000

LATENT_DIM = 128

D_MODEL = 128

N_HEADS = 4

ENCODER_LAYERS = 2

FF_DIM = 256

DROPOUT = 0.10

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

SCENARIOS = [
    "1_property_conditioning",
    "2_property_conditioning",
    "4_property_conditioning",
    "7_property_conditioning",
    "14_property_conditioning"
]

warnings.filterwarnings("ignore")

random.seed(SEED)

np.random.seed(SEED)

torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ================================================================
# 2. CHECK INPUT FILES
# ================================================================

for path in [
    CHECKPOINT_PATH,
    LATENT_ARCHIVE_PATH,
    GENERATED_LATENTS_PATH,
    SOURCE_CSV
]:

    if not os.path.exists(path):

        raise FileNotFoundError(
            f"Required file not found:\n{path}"
        )


os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


print("=" * 75)
print("PARTIAL-CONDITIONED CFM LATENT DECODING")
print("=" * 75)

print("Device:", DEVICE)

if DEVICE.type == "cuda":

    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )


# ================================================================
# 3. LOAD PAIR-LATENT CHECKPOINT
# ================================================================

print("\nLoading PAIR-Latent checkpoint...")

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location="cpu",
    weights_only=False
)

required_keys = [
    "model_state_dict",
    "vocab",
    "token_to_id",
    "chemical_dim",
    "charge_dim",
    "latent_dim",
    "d_model"
]

missing_keys = [
    key
    for key in required_keys
    if key not in checkpoint
]

if missing_keys:

    raise KeyError(
        f"Checkpoint missing keys: {missing_keys}"
    )


vocab = checkpoint["vocab"]

token_to_id = checkpoint["token_to_id"]

id_to_token = {
    int(index): token
    for token, index in token_to_id.items()
}

PAD_ID = int(token_to_id["<PAD>"])

UNK_ID = int(token_to_id["<UNK>"])

BOS_ID = int(token_to_id["<BOS>"])

EOS_ID = int(token_to_id["<EOS>"])


if int(checkpoint["latent_dim"]) != LATENT_DIM:

    raise ValueError(
        "Checkpoint latent dimension does not match 128."
    )


print("Vocabulary size:", len(vocab))

print("Chemical dimension:", checkpoint["chemical_dim"])

print("Charge dimension:", checkpoint["charge_dim"])

print("Latent dimension:", checkpoint["latent_dim"])


# ================================================================
# 4. PAIR-LATENT ARCHITECTURE
#    Recreated from PAIR-Latent V3.2 source.
# ================================================================

class PositionalEncoding(nn.Module):

    def __init__(
        self,
        d_model,
        max_len=512
    ):

        super().__init__()

        position = torch.arange(
            max_len
        ).unsqueeze(1)

        div_term = torch.exp(
            torch.arange(
                0,
                d_model,
                2
            )
            * (
                -math.log(10000.0)
                / d_model
            )
        )

        pe = torch.zeros(
            max_len,
            d_model
        )

        pe[:, 0::2] = torch.sin(
            position * div_term
        )

        pe[:, 1::2] = torch.cos(
            position * div_term
        )

        self.register_buffer(
            "pe",
            pe.unsqueeze(0)
        )

    def forward(self, x):

        return (
            x +
            self.pe[:, :x.size(1)]
        )


def masked_mean(x, mask):

    mask = mask.unsqueeze(-1)

    x = x * mask.float()

    denominator = (
        mask.float()
        .sum(dim=1)
        .clamp(min=1.0)
    )

    return (
        x.sum(dim=1)
        / denominator
    )


class IonTransformerEncoder(nn.Module):

    def __init__(
        self,
        vocab_size,
        d_model,
        nhead,
        num_layers,
        ff_dim,
        dropout=0.1
    ):

        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            d_model,
            padding_idx=PAD_ID
        )

        self.position = PositionalEncoding(
            d_model
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=ff_dim,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
            activation="gelu"
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        self.norm = nn.LayerNorm(
            d_model
        )

    def forward(self, tokens):

        padding_mask = tokens == PAD_ID

        x = self.embedding(tokens)

        x = self.position(x)

        x = self.encoder(
            x,
            src_key_padding_mask=padding_mask
        )

        x = self.norm(x)

        return x, padding_mask


class BidirectionalCrossAttention(nn.Module):

    def __init__(
        self,
        d_model,
        nhead,
        dropout=0.1
    ):

        super().__init__()

        self.cat_to_anion = nn.MultiheadAttention(
            d_model,
            nhead,
            dropout=dropout,
            batch_first=True
        )

        self.anion_to_cat = nn.MultiheadAttention(
            d_model,
            nhead,
            dropout=dropout,
            batch_first=True
        )

        self.norm_cat = nn.LayerNorm(d_model)

        self.norm_anion = nn.LayerNorm(d_model)

        self.fusion = nn.Sequential(

            nn.Linear(
                d_model * 2,
                d_model
            ),

            nn.GELU(),

            nn.LayerNorm(d_model)
        )

    def forward(
        self,
        cat,
        anion,
        cat_mask,
        anion_mask
    ):

        cat_context, _ = self.cat_to_anion(
            query=cat,
            key=anion,
            value=anion,
            key_padding_mask=anion_mask
        )

        anion_context, _ = self.anion_to_cat(
            query=anion,
            key=cat,
            value=cat,
            key_padding_mask=cat_mask
        )

        cat_out = self.norm_cat(
            cat + cat_context
        )

        anion_out = self.norm_anion(
            anion + anion_context
        )

        cat_pool = masked_mean(
            cat_out,
            ~cat_mask
        )

        anion_pool = masked_mean(
            anion_out,
            ~anion_mask
        )

        pair = torch.cat(
            [cat_pool, anion_pool],
            dim=-1
        )

        return self.fusion(pair)


class ChemicalChargeEncoder(nn.Module):

    def __init__(
        self,
        chemical_dim,
        charge_dim,
        output_dim=128
    ):

        super().__init__()

        self.chemical_mlp = nn.Sequential(

            nn.Linear(
                chemical_dim,
                128
            ),

            nn.GELU(),

            nn.LayerNorm(128),

            nn.Linear(
                128,
                128
            ),

            nn.GELU()
        )

        self.charge_mlp = nn.Sequential(

            nn.Linear(
                charge_dim,
                64
            ),

            nn.GELU(),

            nn.LayerNorm(64),

            nn.Linear(
                64,
                64
            ),

            nn.GELU()
        )

        self.output = nn.Sequential(

            nn.Linear(
                192,
                output_dim
            ),

            nn.GELU(),

            nn.LayerNorm(output_dim)
        )

    def forward(
        self,
        chemical,
        charge
    ):

        c = self.chemical_mlp(chemical)

        q = self.charge_mlp(charge)

        return self.output(
            torch.cat(
                [c, q],
                dim=-1
            )
        )


class PropertyEncoder(nn.Module):

    def __init__(
        self,
        num_properties=14,
        output_dim=128
    ):

        super().__init__()

        self.encoder = nn.Sequential(

            nn.Linear(
                num_properties,
                64
            ),

            nn.GELU(),

            nn.LayerNorm(64),

            nn.Linear(
                64,
                output_dim
            ),

            nn.GELU(),

            nn.LayerNorm(output_dim)
        )

    def forward(self, properties):

        return self.encoder(properties)


class PairLatentVAE(nn.Module):

    def __init__(
        self,
        vocab_size,
        chemical_dim,
        charge_dim,
        d_model=128,
        n_heads=4,
        encoder_layers=2,
        ff_dim=256,
        latent_dim=128,
        dropout=0.1,
        num_properties=14
    ):

        super().__init__()

        self.d_model = d_model

        self.latent_dim = latent_dim

        self.cation_encoder = IonTransformerEncoder(
            vocab_size,
            d_model,
            n_heads,
            encoder_layers,
            ff_dim,
            dropout
        )

        self.anion_encoder = IonTransformerEncoder(
            vocab_size,
            d_model,
            n_heads,
            encoder_layers,
            ff_dim,
            dropout
        )

        self.cross_attention = BidirectionalCrossAttention(
            d_model,
            n_heads,
            dropout
        )

        self.chemical_charge = ChemicalChargeEncoder(
            chemical_dim,
            charge_dim,
            output_dim=128
        )

        self.mlp_fusion = nn.Sequential(

            nn.Linear(256, 384),

            nn.GELU(),

            nn.LayerNorm(384),

            nn.Dropout(dropout),

            nn.Linear(384, 256),

            nn.GELU(),

            nn.LayerNorm(256)
        )

        self.property_encoder = PropertyEncoder(
            num_properties,
            128
        )

        self.property_fusion = nn.Sequential(

            nn.Linear(256 + 128, 256),

            nn.GELU(),

            nn.LayerNorm(256),

            nn.Dropout(dropout),

            nn.Linear(256, 128),

            nn.GELU(),

            nn.LayerNorm(128)
        )

        self.vae_input = nn.Sequential(

            nn.Linear(256 + 128, 256),

            nn.GELU(),

            nn.LayerNorm(256)
        )

        self.fc_mu = nn.Linear(
            256,
            latent_dim
        )

        self.fc_logvar = nn.Linear(
            256,
            latent_dim
        )

        self.property_head = nn.Sequential(

            nn.Linear(
                latent_dim,
                128
            ),

            nn.GELU(),

            nn.LayerNorm(128),

            nn.Linear(
                128,
                num_properties
            )
        )

        self.z_projection = nn.Sequential(

            nn.Linear(
                latent_dim,
                64
            ),

            nn.GELU(),

            nn.Linear(64, 64)
        )

        self.property_projection = nn.Sequential(

            nn.Linear(
                128,
                64
            ),

            nn.GELU(),

            nn.Linear(64, 64)
        )

        # Separate cation decoder

        self.cation_decoder = nn.TransformerDecoder(

            nn.TransformerDecoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=ff_dim,
                dropout=dropout,
                batch_first=True,
                norm_first=True,
                activation="gelu"
            ),

            num_layers=2
        )

        # Separate anion decoder

        self.anion_decoder = nn.TransformerDecoder(

            nn.TransformerDecoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=ff_dim,
                dropout=dropout,
                batch_first=True,
                norm_first=True,
                activation="gelu"
            ),

            num_layers=2
        )

        self.decoder_embedding = nn.Embedding(
            vocab_size,
            d_model,
            padding_idx=PAD_ID
        )

        self.decoder_position = PositionalEncoding(
            d_model
        )

        self.cation_output = nn.Linear(
            d_model,
            vocab_size
        )

        self.anion_output = nn.Linear(
            d_model,
            vocab_size
        )

        self.latent_to_memory = nn.Sequential(

            nn.Linear(
                latent_dim,
                d_model
            ),

            nn.GELU(),

            nn.LayerNorm(d_model)
        )


# ================================================================
# 5. INITIALIZE MODEL AND LOAD WEIGHTS
# ================================================================

print("\nInitializing PAIR-Latent model...")

model = PairLatentVAE(

    vocab_size=len(vocab),

    chemical_dim=int(
        checkpoint["chemical_dim"]
    ),

    charge_dim=int(
        checkpoint["charge_dim"]
    ),

    d_model=int(
        checkpoint["d_model"]
    ),

    n_heads=N_HEADS,

    encoder_layers=ENCODER_LAYERS,

    ff_dim=FF_DIM,

    latent_dim=LATENT_DIM,

    dropout=DROPOUT,

    num_properties=14
)

model.load_state_dict(
    checkpoint["model_state_dict"],
    strict=True
)

model = model.to(DEVICE)

model.eval()

print("PAIR-Latent checkpoint loaded successfully.")


# ================================================================
# 6. AUTOREGRESSIVE SELFIES DECODING
# ================================================================

@torch.inference_mode()
def decode_component(
    latents,
    component
):

    if component == "cation":

        decoder = model.cation_decoder

        output_layer = model.cation_output

    elif component == "anion":

        decoder = model.anion_decoder

        output_layer = model.anion_output

    else:

        raise ValueError(
            "Component must be cation or anion."
        )

    latents = torch.as_tensor(
        latents,
        dtype=torch.float32,
        device=DEVICE
    )

    # Latent vector -> decoder memory

    memory = model.latent_to_memory(
        latents
    ).unsqueeze(1)

    batch_size = latents.size(0)

    tokens = torch.full(
        (batch_size, 1),
        BOS_ID,
        dtype=torch.long,
        device=DEVICE
    )

    finished = torch.zeros(
        batch_size,
        dtype=torch.bool,
        device=DEVICE
    )

    for step in range(
        MAX_SELFIES_LEN - 1
    ):

        # Decoder embedding

        embedded = model.decoder_embedding(
            tokens
        )

        embedded = model.decoder_position(
            embedded
        )

        sequence_length = tokens.size(1)

        # Causal mask

        causal_mask = torch.triu(

            torch.ones(
                sequence_length,
                sequence_length,
                dtype=torch.bool,
                device=DEVICE
            ),

            diagonal=1
        )

        decoded = decoder(
            embedded,
            memory,
            tgt_mask=causal_mask
        )

        logits = output_layer(
            decoded[:, -1, :]
        )

        # Do not generate PAD or BOS.

        logits[:, PAD_ID] = -1e9

        logits[:, BOS_ID] = -1e9

        next_token = torch.argmax(
            logits,
            dim=-1
        )

        # Keep completed sequences at EOS.

        next_token = torch.where(

            finished,

            torch.full_like(
                next_token,
                EOS_ID
            ),

            next_token
        )

        tokens = torch.cat(
            [
                tokens,
                next_token.unsqueeze(1)
            ],
            dim=1
        )

        finished |= (
            next_token == EOS_ID
        )

        if bool(finished.all()):

            break

    return tokens.cpu().numpy()


# ================================================================
# 7. TOKEN IDS TO SELFIES
# ================================================================

def ids_to_selfies(token_ids):

    tokens = []

    unknown_count = 0

    eos_found = False

    for token_id in token_ids:

        token_id = int(token_id)

        if token_id == BOS_ID:

            continue

        if token_id == EOS_ID:

            eos_found = True

            break

        if token_id == PAD_ID:

            break

        token = id_to_token.get(
            token_id
        )

        if token is None or token == "<UNK>":

            unknown_count += 1

            continue

        tokens.append(token)

    selfies_string = "".join(tokens)

    return (
        selfies_string,
        unknown_count,
        eos_found
    )


# ================================================================
# 8. SELFIES TO CANONICAL SMILES
# ================================================================

def selfies_to_smiles(selfies_string):

    if not selfies_string:

        return None

    try:

        smiles = sf.decoder(
            selfies_string
        )

        mol = Chem.MolFromSmiles(
            smiles
        )

        if mol is None:

            return None

        return Chem.MolToSmiles(
            mol,
            canonical=True
        )

    except Exception:

        return None


# ================================================================
# 9. FORMAL CHARGE
# ================================================================

def calculate_formal_charge(smiles):

    if smiles is None:

        return None

    mol = Chem.MolFromSmiles(
        smiles
    )

    if mol is None:

        return None

    return int(
        sum(
            atom.GetFormalCharge()
            for atom in mol.GetAtoms()
        )
    )


# ================================================================
# 10. DECODE A BATCH OF LATENTS
# ================================================================

def decode_batch(latents):

    cation_ids = decode_component(
        latents,
        "cation"
    )

    anion_ids = decode_component(
        latents,
        "anion"
    )

    results = []

    for i in range(len(latents)):

        cat_selfies, cat_unknown, cat_eos = (
            ids_to_selfies(cation_ids[i])
        )

        an_selfies, an_unknown, an_eos = (
            ids_to_selfies(anion_ids[i])
        )

        cat_smiles = selfies_to_smiles(
            cat_selfies
        )

        an_smiles = selfies_to_smiles(
            an_selfies
        )

        cat_charge = calculate_formal_charge(
            cat_smiles
        )

        an_charge = calculate_formal_charge(
            an_smiles
        )

        cat_valid = (
            cat_smiles is not None
        )

        an_valid = (
            an_smiles is not None
        )

        pair_valid = (
            cat_valid and an_valid
        )

        correct_charge = (

            pair_valid

            and cat_charge is not None

            and an_charge is not None

            and cat_charge > 0

            and an_charge < 0
        )

        if pair_valid:

            pair_smiles = (
                f"{cat_smiles}.{an_smiles}"
            )

        else:

            pair_smiles = None

        results.append({

            "cation_selfies": cat_selfies,

            "anion_selfies": an_selfies,

            "cation_smiles": cat_smiles,

            "anion_smiles": an_smiles,

            "ionic_liquid_smiles": pair_smiles,

            "cation_valid": bool(cat_valid),

            "anion_valid": bool(an_valid),

            "pair_valid": bool(pair_valid),

            "cation_formal_charge": cat_charge,

            "anion_formal_charge": an_charge,

            "charge_signs_correct": bool(
                correct_charge
            ),

            "cation_unknown_tokens": int(
                cat_unknown
            ),

            "anion_unknown_tokens": int(
                an_unknown
            ),

            "cation_eos_generated": bool(
                cat_eos
            ),

            "anion_eos_generated": bool(
                an_eos
            )

        })

    return results


# ================================================================
# 11. DECODE COMPLETE LATENT ARRAY IN BATCHES
# ================================================================

def decode_all(
    latents,
    description
):

    all_results = []

    for start in tqdm(

        range(
            0,
            len(latents),
            BATCH_SIZE
        ),

        desc=description,

        unit="batch"
    ):

        batch = latents[
            start:start + BATCH_SIZE
        ]

        batch_results = decode_batch(
            batch
        )

        all_results.extend(
            batch_results
        )

    return all_results


# ================================================================
# 12. DECODING SUMMARY
# ================================================================

def calculate_summary(
    results,
    scenario,
    source
):

    total = len(results)

    cation_valid = sum(
        r["cation_valid"]
        for r in results
    )

    anion_valid = sum(
        r["anion_valid"]
        for r in results
    )

    pair_valid = sum(
        r["pair_valid"]
        for r in results
    )

    correct_charge = sum(
        r["charge_signs_correct"]
        for r in results
    )

    valid_pairs = [

        r["ionic_liquid_smiles"]

        for r in results

        if r["pair_valid"]
    ]

    unique_pairs = len(
        set(valid_pairs)
    )

    unique_cations = len({

        r["cation_smiles"]

        for r in results

        if r["cation_valid"]
    })

    unique_anions = len({

        r["anion_smiles"]

        for r in results

        if r["anion_valid"]
    })

    return {

        "scenario": scenario,

        "source": source,

        "n_samples": total,

        "cation_valid_count": cation_valid,

        "cation_valid_percent": (
            100 * cation_valid / max(total, 1)
        ),

        "anion_valid_count": anion_valid,

        "anion_valid_percent": (
            100 * anion_valid / max(total, 1)
        ),

        "both_ions_valid_count": pair_valid,

        "both_ions_valid_percent": (
            100 * pair_valid / max(total, 1)
        ),

        "correct_charge_sign_count": correct_charge,

        "correct_charge_sign_percent_all": (
            100 * correct_charge / max(total, 1)
        ),

        "correct_charge_sign_percent_valid_pairs": (
            100 * correct_charge / max(pair_valid, 1)
        ),

        "unique_valid_pairs": unique_pairs,

        "unique_pair_percent_of_valid": (
            100 * unique_pairs / max(pair_valid, 1)
        ),

        "unique_cations": unique_cations,

        "unique_anions": unique_anions,

        "cation_eos_percent": (
            100 * sum(
                r["cation_eos_generated"]
                for r in results
            ) / max(total, 1)
        ),

        "anion_eos_percent": (
            100 * sum(
                r["anion_eos_generated"]
                for r in results
            ) / max(total, 1)
        ),

        "mean_unknown_tokens_cation": float(
            np.mean([
                r["cation_unknown_tokens"]
                for r in results
            ])
        ),

        "mean_unknown_tokens_anion": float(
            np.mean([
                r["anion_unknown_tokens"]
                for r in results
            ])
        )
    }


# ================================================================
# 13. LOAD GENERATED PARTIAL-CFM LATENTS
# ================================================================

print("\nLoading generated partial-CFM latents...")

generated_archive = np.load(
    GENERATED_LATENTS_PATH
)

scenario_latents = {}

for scenario in SCENARIOS:

    key = scenario + "_latents"

    if key not in generated_archive.files:

        print(
            "WARNING: Missing scenario:",
            key
        )

        continue

    latents = np.asarray(
        generated_archive[key],
        dtype=np.float32
    )

    # Original generated arrays may have:
    # (conditions, candidates, 128)

    if latents.ndim > 2:

        latents = latents.reshape(
            -1,
            latents.shape[-1]
        )

    if (
        latents.ndim != 2
        or latents.shape[1] != LATENT_DIM
    ):

        raise ValueError(
            f"Unexpected shape for {key}: {latents.shape}"
        )

    finite_mask = np.isfinite(
        latents
    ).all(axis=1)

    latents = latents[
        finite_mask
    ]

    if len(latents) == 0:

        print(
            "WARNING: No valid latent vectors:",
            scenario
        )

        continue

    scenario_latents[scenario] = latents

    print(
        f"{scenario}: {latents.shape}"
    )


if not scenario_latents:

    raise RuntimeError(
        "No generated latent arrays were found."
    )


# ================================================================
# 14. DECODE GENERATED PARTIAL-CFM LATENTS
# ================================================================

print("\n" + "=" * 75)

print("DECODING GENERATED PARTIAL-CFM LATENTS")

print("=" * 75)

all_summaries = []

all_generated_frames = []

for scenario, latents in scenario_latents.items():

    print("\n" + "-" * 75)

    print("Scenario:", scenario)

    print("Latent shape:", latents.shape)

    results = decode_all(
        latents,
        scenario
    )

    for i, result in enumerate(results):

        result["sample_index"] = i

        result["latent_norm"] = float(
            np.linalg.norm(latents[i])
        )

    summary = calculate_summary(
        results,
        scenario,
        "generated"
    )

    all_summaries.append(
        summary
    )

    results_df = pd.DataFrame(
        results
    )

    results_df.insert(
        0,
        "scenario",
        scenario
    )

    scenario_path = os.path.join(
        OUTPUT_DIR,
        f"{scenario}_decoded_ionic_liquids.csv"
    )

    results_df.to_csv(
        scenario_path,
        index=False
    )

    all_generated_frames.append(
        results_df
    )

    print(
        f"Cation validity: "
        f"{summary['cation_valid_percent']:.2f}%"
    )

    print(
        f"Anion validity: "
        f"{summary['anion_valid_percent']:.2f}%"
    )

    print(
        f"Both ions valid: "
        f"{summary['both_ions_valid_percent']:.2f}%"
    )

    print(
        f"Correct charge signs among valid pairs: "
        f"{summary['correct_charge_sign_percent_valid_pairs']:.2f}%"
    )

    print(
        f"Unique valid pairs: "
        f"{summary['unique_valid_pairs']:,}"
    )


# ================================================================
# 15. REAL HELD-OUT TEST LATENT BASELINE
# ================================================================

print("\n" + "=" * 75)

print("REAL HELD-OUT TEST LATENT DECODER BASELINE")

print("=" * 75)

latent_archive = np.load(
    LATENT_ARCHIVE_PATH
)

required_latent_keys = [
    "test_mu",
    "test_indices"
]

for key in required_latent_keys:

    if key not in latent_archive.files:

        raise KeyError(
            f"Missing {key} in latent archive."
        )


real_test_latents = np.asarray(
    latent_archive["test_mu"],
    dtype=np.float32
)

test_indices = np.asarray(
    latent_archive["test_indices"],
    dtype=np.int64
)

if len(real_test_latents) != len(test_indices):

    raise ValueError(
        "test_mu and test_indices lengths do not match."
    )


# ================================================================
# 16. RECONSTRUCT ORIGINAL TEST SMILES ALIGNMENT
# ================================================================

print(
    "\nPreparing original held-out SMILES..."
)

df = pd.read_csv(
    SOURCE_CSV
)

smiles_candidates = [
    "smiles",
    "SMILES",
    "Smiles",
    "SMILES_String"
]

smiles_column = next(
    (
        c for c in smiles_candidates
        if c in df.columns
    ),
    None
)

if smiles_column is None:

    raise ValueError(
        "Could not identify SMILES column."
    )


property_aliases = [

    ["structured-viscosity", "structured_viscosity"],

    ["electrical_conductivity", "electrical conductivity"],

    ["equilibrium_pressure", "equilibrium pressure"],

    ["equilibrium_temperature", "equilibrium temperature"],

    ["normal_melting_temperature", "normal melting temperature"],

    ["IL-melting-point", "IL-melting-point-1", "IL_melting_point"],

    ["surface_tension_liquid_gas", "surface_tension"],

    ["heat-capacity", "heat-capacity-1", "heat_capacity"],

    ["Isobaric Coefficient", "Isobaric_Coefficient", "isobaric_coefficient"],

    ["heat_capacity_at_vapor_saturation_pressure"],

    ["specific density", "specific_density"],

    ["refractive_index"],

    ["thermal-conductivity", "thermal-conductivity-1", "thermal_conductivity"],

    ["speed_of_sound"]
]


resolved_properties = []

for aliases in property_aliases:

    found = next(
        (
            c for c in aliases
            if c in df.columns
        ),
        None
    )

    if found is None:

        raise ValueError(
            f"Missing property column. Tried: {aliases}"
        )

    resolved_properties.append(
        found
    )


# Match the PAIR-Latent data cleaning:
# 1. Convert properties to numeric.
# 2. Drop rows with missing properties.
# 3. Remove invalid ionic-liquid SMILES.

for column in resolved_properties:

    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )


df = df.dropna(
    subset=[
        smiles_column
    ] + resolved_properties
).reset_index(
    drop=True
)


valid_mask = []

canonical_pairs = []

for smiles in tqdm(
    df[smiles_column].astype(str).tolist(),
    desc="Validating source SMILES",
    unit="row"
):

    parts = smiles.split(".")

    valid = False

    if len(parts) == 2:

        cat_mol = Chem.MolFromSmiles(
            parts[0]
        )

        an_mol = Chem.MolFromSmiles(
            parts[1]
        )

        if (
            cat_mol is not None
            and an_mol is not None
        ):

            valid = True

            canonical_pairs.append((

                Chem.MolToSmiles(
                    cat_mol,
                    canonical=True
                ),

                Chem.MolToSmiles(
                    an_mol,
                    canonical=True
                )
            ))

    valid_mask.append(valid)


df = df.loc[
    np.asarray(
        valid_mask,
        dtype=bool
    )
].reset_index(
    drop=True
)


if len(canonical_pairs) != len(df):

    raise RuntimeError(
        "Could not reconstruct source SMILES alignment."
    )


if (
    test_indices.min() < 0
    or test_indices.max() >= len(canonical_pairs)
):

    raise IndexError(
        "test_indices are outside the cleaned source dataset."
    )


real_target_pairs = [

    canonical_pairs[int(i)]

    for i in test_indices
]


# ================================================================
# 17. SELECT REAL TEST LATENTS
# ================================================================

rng = np.random.default_rng(
    SEED
)

n_baseline = min(
    REAL_TEST_BASELINE_SIZE,
    len(real_test_latents)
)

selected_indices = rng.choice(
    len(real_test_latents),
    size=n_baseline,
    replace=False
)

baseline_latents = real_test_latents[
    selected_indices
]

baseline_targets = [

    real_target_pairs[int(i)]

    for i in selected_indices
]


print(
    "Real test latent samples:",
    len(baseline_latents)
)


# ================================================================
# 18. DECODE REAL TEST LATENTS
# ================================================================

baseline_results = decode_all(
    baseline_latents,
    "real_test_mu_baseline"
)

for i, result in enumerate(baseline_results):

    target_cation, target_anion = baseline_targets[i]

    result["sample_index"] = int(
        selected_indices[i]
    )

    result["target_cation_smiles"] = (
        target_cation
    )

    result["target_anion_smiles"] = (
        target_anion
    )

    result["cation_exact_match"] = (

        result["cation_smiles"] == target_cation
    )

    result["anion_exact_match"] = (

        result["anion_smiles"] == target_anion
    )

    result["pair_exact_match"] = (

        result["cation_exact_match"]

        and result["anion_exact_match"]
    )


baseline_summary = calculate_summary(
    baseline_results,
    "real_test_mu_baseline",
    "real_heldout"
)


baseline_summary.update({

    "cation_exact_match_percent": (

        100 * np.mean([
            r["cation_exact_match"]
            for r in baseline_results
        ])
    ),

    "anion_exact_match_percent": (

        100 * np.mean([
            r["anion_exact_match"]
            for r in baseline_results
        ])
    ),

    "pair_exact_match_percent": (

        100 * np.mean([
            r["pair_exact_match"]
            for r in baseline_results
        ])
    )
})


all_summaries.append(
    baseline_summary
)


baseline_df = pd.DataFrame(
    baseline_results
)

baseline_df.to_csv(

    os.path.join(
        OUTPUT_DIR,
        "real_test_mu_decoder_baseline.csv"
    ),

    index=False
)


print("\nReal held-out decoder baseline:")

print(
    "Both ions valid:",
    f"{baseline_summary['both_ions_valid_percent']:.2f}%"
)

print(
    "Correct charge signs among valid pairs:",
    f"{baseline_summary['correct_charge_sign_percent_valid_pairs']:.2f}%"
)

print(
    "Exact cation reconstruction:",
    f"{baseline_summary['cation_exact_match_percent']:.2f}%"
)

print(
    "Exact anion reconstruction:",
    f"{baseline_summary['anion_exact_match_percent']:.2f}%"
)

print(
    "Exact pair reconstruction:",
    f"{baseline_summary['pair_exact_match_percent']:.2f}%"
)


# ================================================================
# 19. SAVE COMBINED RESULTS
# ================================================================

summary_df = pd.DataFrame(
    all_summaries
)

summary_path = os.path.join(
    OUTPUT_DIR,
    "partial_cfm_latent_decoding_summary.csv"
)

summary_df.to_csv(
    summary_path,
    index=False
)


if all_generated_frames:

    combined_df = pd.concat(
        all_generated_frames,
        ignore_index=True
    )

    combined_path = os.path.join(
        OUTPUT_DIR,
        "all_generated_ionic_liquid_candidates.csv"
    )

    combined_df.to_csv(
        combined_path,
        index=False
    )


# ================================================================
# 20. SAVE JSON REPORT
# ================================================================

report = {

    "description": (
        "Decoding evaluation of partially conditioned "
        "CFM latent vectors using PAIR-Latent V3.2."
    ),

    "checkpoint": CHECKPOINT_PATH,

    "latent_source": (
        "PAIR-Latent deterministic mu"
    ),

    "decoding_method": (
        "Autoregressive greedy SELFIES decoding"
    ),

    "latent_dimension": LATENT_DIM,

    "max_selfies_length": MAX_SELFIES_LEN,

    "real_test_baseline_samples": int(
        n_baseline
    ),

    "results": all_summaries,

    "notes": [

        "SELFIES are converted to canonical SMILES.",

        "RDKit determines molecular validity.",

        "Correct charge signs require cation net charge > 0 "
        "and anion net charge < 0.",

        "Exact reconstruction is evaluated only on real "
        "held-out test latents.",

        "Generated property consistency is evaluated separately.",

        "The generated ionic-liquid pair format is "
        "cation_smiles.anion_smiles."
    ]
}


json_path = os.path.join(
    OUTPUT_DIR,
    "partial_cfm_latent_decoding_report.json"
)

with open(
    json_path,
    "w"
) as f:

    json.dump(
        report,
        f,
        indent=2
    )


# ================================================================
# 21. FINAL SUMMARY
# ================================================================

print("\n" + "=" * 75)

print("PARTIAL-CFM LATENT DECODING COMPLETE")

print("=" * 75)

print(
    summary_df.to_string(
        index=False
    )
)

print("\nSaved results:")

print(OUTPUT_DIR)

print("\nNo model training was performed.")

print("No checkpoint weights were modified.")

print("DONE.")
