
import os
import sys
import math
import time
import random
import warnings
import copy
import json

import numpy as np
import pandas as pd

from tqdm.auto import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import Dataset, DataLoader

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    r2_score,
    mean_squared_error,
    mean_absolute_error
)
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from scipy.stats import spearmanr

from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski, rdMolDescriptors

import selfies as sf


# ==============================================================================
# 1. CONFIGURATION
# ==============================================================================

SEED = 42

DATA_PATH = "/home/rana/Pair_Latent_Phase/expanded_ILs_predicted (1).csv"

OUTPUT_DIR = "/home/rana/Pair_Latent_Phase/pair_latent_full-1"

# None = use complete dataset
MAX_SAMPLES = None

# Training
BATCH_SIZE = 256
EPOCHS = 30
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 5e-5

# Model
D_MODEL = 128
N_HEADS = 4
ENCODER_LAYERS = 2
FF_DIM = 256
LATENT_DIM = 128
DROPOUT = 0.10

# SELFIES
MAX_SELFIES_LEN = 256

# Optimization
GRAD_CLIP = 1.0
PATIENCE = 8

# Loss weights
BETA_MAX = 0.02

LAMBDA_RECON = 1.0
LAMBDA_PROPERTY = 1.0
LAMBDA_GEOMETRY = 0.10
LAMBDA_NEIGHBOR = 0.10
LAMBDA_INFONCE = 0.05

INFO_NCE_TEMPERATURE = 0.07

# Property-neighbor settings
PROPERTY_NEIGHBORS = 8
PROPERTY_NEIGHBOR_TEMPERATURE = 0.20

NUM_WORKERS = 4

PIN_MEMORY = True

warnings.filterwarnings("ignore")


# ==============================================================================
# 2. REPRODUCIBILITY
# ==============================================================================

def set_seed(seed=42):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = True

    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass


set_seed(SEED)


# ==============================================================================
# 3. DEVICE
# ==============================================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

AMP_ENABLED = DEVICE.type == "cuda"

if AMP_ENABLED:
    AMP_DTYPE = torch.float16
else:
    AMP_DTYPE = torch.float32


# ==============================================================================
# 4. OUTPUT DIRECTORY
# ==============================================================================

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# ==============================================================================
# 5. PROPERTY COLUMNS
# ==============================================================================

PROPERTY_COLUMNS = [
    "structured-viscosity",
    "electrical_conductivity",
    "equilibrium_pressure",
    "equilibrium_temperature",
    "normal_melting_temperature",
    "IL-melting-point",
    "surface_tension_liquid_gas",
    "heat-capacity",
    "Isobaric Coefficient",
    "heat_capacity_at_vapor_saturation_pressure",
    "specific density",
    "refractive_index",
    "thermal-conductivity",
    "speed_of_sound"
]


# ==============================================================================
# 6. PROPERTY COLUMN ALIASES
# ==============================================================================

PROPERTY_ALIASES = {

    "structured-viscosity": [
        "structured-viscosity",
        "structured_viscosity"
    ],

    "electrical_conductivity": [
        "electrical_conductivity",
        "electrical conductivity"
    ],

    "equilibrium_pressure": [
        "equilibrium_pressure",
        "equilibrium pressure"
    ],

    "equilibrium_temperature": [
        "equilibrium_temperature",
        "equilibrium temperature"
    ],

    "normal_melting_temperature": [
        "normal_melting_temperature",
        "normal melting temperature"
    ],

    "IL-melting-point": [
        "IL-melting-point",
        "IL-melting-point-1",
        "IL_melting_point"
    ],

    "surface_tension_liquid_gas": [
        "surface_tension_liquid_gas",
        "surface_tension"
    ],

    "heat-capacity": [
        "heat-capacity",
        "heat-capacity-1",
        "heat_capacity"
    ],

    "Isobaric Coefficient": [
        "Isobaric Coefficient",
        "Isobaric_Coefficient",
        "isobaric_coefficient"
    ],

    "heat_capacity_at_vapor_saturation_pressure": [
        "heat_capacity_at_vapor_saturation_pressure"
    ],

    "specific density": [
        "specific density",
        "specific_density"
    ],

    "refractive_index": [
        "refractive_index"
    ],

    "thermal-conductivity": [
        "thermal-conductivity",
        "thermal-conductivity-1",
        "thermal_conductivity"
    ],

    "speed_of_sound": [
        "speed_of_sound"
    ]
}


# ==============================================================================
# 7. UTILITY
# ==============================================================================

def find_column(df, aliases):

    for col in aliases:

        if col in df.columns:
            return col

    return None


def count_parameters(model):

    total = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    return total, trainable


# ==============================================================================
# 8. LOAD DATA
# ==============================================================================

print("=" * 80)
print("PAIR-LATENT V3.2")
print("=" * 80)

print(
    f"PyTorch version : {torch.__version__}"
)

print(
    f"Device          : {DEVICE}"
)

if torch.cuda.is_available():

    print(
        f"GPU             : {torch.cuda.get_device_name(0)}"
    )

    memory_gb = (
        torch.cuda.get_device_properties(0).total_memory
        / (1024 ** 3)
    )

    print(
        f"GPU memory      : {memory_gb:.2f} GB"
    )

else:

    print("GPU             : Not available")


print()
print("=" * 80)
print("LOADING DATA")
print("=" * 80)


df = pd.read_csv(DATA_PATH)

print(
    f"Original dataset shape: {df.shape}"
)


# ==============================================================================
# 9. IDENTIFY SMILES COLUMN
# ==============================================================================

smiles_candidates = [
    "smiles",
    "SMILES",
    "Smiles",
    "SMILES_String"
]

SMILES_COLUMN = None

for col in smiles_candidates:

    if col in df.columns:

        SMILES_COLUMN = col
        break


if SMILES_COLUMN is None:

    raise ValueError(
        "Could not find SMILES column."
    )


print(
    f"SMILES column: {SMILES_COLUMN}"
)


# ==============================================================================
# 10. IDENTIFY PROPERTY COLUMNS
# ==============================================================================

resolved_properties = {}

for canonical_name, aliases in PROPERTY_ALIASES.items():

    found = find_column(
        df,
        aliases
    )

    if found is None:

        raise ValueError(
            f"Missing property column for: {canonical_name}"
        )

    resolved_properties[canonical_name] = found


print(
    f"Number of properties: {len(resolved_properties)}"
)

print()


# ==============================================================================
# 11. CLEAN PROPERTY DATA
# ==============================================================================

print("Cleaning property data...")


for canonical_name, actual_name in resolved_properties.items():

    df[actual_name] = pd.to_numeric(
        df[actual_name],
        errors="coerce"
    )


required_columns = [
    SMILES_COLUMN
] + list(
    resolved_properties.values()
)


df = df.dropna(
    subset=required_columns
).reset_index(
    drop=True
)


print(
    f"Dataset after NaN removal: {len(df):,} rows"
)


# ==============================================================================
# 12. OPTIONAL SAMPLE LIMIT
# ==============================================================================

if MAX_SAMPLES is not None:

    if len(df) > MAX_SAMPLES:

        df = df.sample(
            n=MAX_SAMPLES,
            random_state=SEED
        ).reset_index(
            drop=True
        )

        print(
            f"Using MAX_SAMPLES={MAX_SAMPLES:,}"
        )


# ==============================================================================
# 13. INITIAL DATA SPLIT
# ==============================================================================

indices = np.arange(
    len(df)
)


train_idx, temp_idx = train_test_split(
    indices,
    test_size=0.20,
    random_state=SEED
)


val_idx, test_idx = train_test_split(
    temp_idx,
    test_size=0.50,
    random_state=SEED
)


print()
print("Dataset split:")

print(
    f"Train: {len(train_idx):,}"
)

print(
    f"Val  : {len(val_idx):,}"
)

print(
    f"Test : {len(test_idx):,}"
)


# ==============================================================================
# 14. SPLIT IONIC-LIQUID SMILES
# ==============================================================================

def split_ionic_liquid(smiles):

    if not isinstance(smiles, str):
        return None, None

    parts = smiles.split(".")

    if len(parts) != 2:
        return None, None

    return parts[0], parts[1]


# ==============================================================================
# 15. VALIDATE MOLECULES
# ==============================================================================

print()
print("Validating ionic-liquid SMILES...")


valid_mask = np.zeros(
    len(df),
    dtype=bool
)

cation_smiles_list = []
anion_smiles_list = []


for i, smiles in enumerate(
    tqdm(
        df[SMILES_COLUMN].values,
        desc="SMILES validation",
        unit="IL"
    )
):

    cation, anion = split_ionic_liquid(
        smiles
    )

    if cation is None:
        continue

    mol_c = Chem.MolFromSmiles(
        cation
    )

    mol_a = Chem.MolFromSmiles(
        anion
    )

    if mol_c is None or mol_a is None:
        continue

    valid_mask[i] = True

    cation_smiles_list.append(
        cation
    )

    anion_smiles_list.append(
        anion
    )


invalid_count = (
    len(df) -
    int(valid_mask.sum())
)


print(
    f"Invalid rows removed: {invalid_count:,}"
)

print(
    f"Valid dataset: {valid_mask.sum():,} rows"
)


# ==============================================================================
# 16. APPLY VALID MASK
# ==============================================================================

old_to_new = -np.ones(
    len(df),
    dtype=np.int64
)

valid_original_indices = np.where(
    valid_mask
)[0]

for new_i, old_i in enumerate(
    valid_original_indices
):

    old_to_new[old_i] = new_i


df = df.iloc[
    valid_original_indices
].reset_index(
    drop=True
)


cation_smiles = cation_smiles_list

anion_smiles = anion_smiles_list


# Update split indices after invalid-row removal
train_idx = np.array([
    old_to_new[i]
    for i in train_idx
    if old_to_new[i] >= 0
])

val_idx = np.array([
    old_to_new[i]
    for i in val_idx
    if old_to_new[i] >= 0
])

test_idx = np.array([
    old_to_new[i]
    for i in test_idx
    if old_to_new[i] >= 0
])


print()
print(
    f"Training samples after filtering: {len(train_idx):,}"
)

print(
    f"Validation samples after filtering: {len(val_idx):,}"
)

print(
    f"Test samples after filtering: {len(test_idx):,}"
)


# ==============================================================================
# 17. BUILD SELFIES
# ==============================================================================

print()
print("Building SELFIES vocabulary...")


cation_selfies = []
anion_selfies = []


for smiles in tqdm(
    cation_smiles,
    desc="Cation SELFIES",
    unit="mol"
):

    try:

        s = sf.encoder(
            smiles
        )

        cation_selfies.append(
            s
        )

    except Exception:

        cation_selfies.append("")


for smiles in tqdm(
    anion_smiles,
    desc="Anion SELFIES",
    unit="mol"
):

    try:

        s = sf.encoder(
            smiles
        )

        anion_selfies.append(
            s
        )

    except Exception:

        anion_selfies.append("")


# ==============================================================================
# 18. SELFIES TOKENIZATION
# ==============================================================================

print()
print("Tokenizing SELFIES...")


SPECIAL_TOKENS = [
    "<PAD>",
    "<UNK>",
    "<BOS>",
    "<EOS>"
]


all_tokens = set()


for s in tqdm(
    cation_selfies,
    desc="Collecting cation tokens",
    unit="mol"
):

    all_tokens.update(
        list(sf.split_selfies(s))
    )


for s in tqdm(
    anion_selfies,
    desc="Collecting anion tokens",
    unit="mol"
):

    all_tokens.update(
        list(sf.split_selfies(s))
    )


vocab = SPECIAL_TOKENS + sorted(
    all_tokens
)


token_to_id = {
    token: i
    for i, token in enumerate(vocab)
}

id_to_token = {
    i: token
    for token, i in token_to_id.items()
}


PAD_ID = token_to_id["<PAD>"]
UNK_ID = token_to_id["<UNK>"]
BOS_ID = token_to_id["<BOS>"]
EOS_ID = token_to_id["<EOS>"]


print(
    f"Vocabulary size: {len(vocab)}"
)


# ==============================================================================
# 19. TOKENIZE SELFIES
# ==============================================================================

def tokenize_selfies(
    selfies_string,
    max_len=MAX_SELFIES_LEN
):

    tokens = list(
        sf.split_selfies(
            selfies_string
        )
    )

    tokens = tokens[
        : max_len - 2
    ]

    ids = [
        BOS_ID
    ]

    for token in tokens:

        ids.append(
            token_to_id.get(
                token,
                UNK_ID
            )
        )

    ids.append(
        EOS_ID
    )

    return ids


cation_token_ids = []
anion_token_ids = []


for s in tqdm(
    cation_selfies,
    desc="Tokenizing cations",
    unit="mol"
):

    cation_token_ids.append(
        tokenize_selfies(s)
    )


for s in tqdm(
    anion_selfies,
    desc="Tokenizing anions",
    unit="mol"
):

    anion_token_ids.append(
        tokenize_selfies(s)
    )


cation_lengths = np.array([
    len(x)
    for x in cation_token_ids
])

anion_lengths = np.array([
    len(x)
    for x in anion_token_ids
])


print(
    f"Cation SELFIES length: "
    f"min={cation_lengths.min()}, "
    f"mean={cation_lengths.mean():.2f}, "
    f"max={cation_lengths.max()}"
)

print(
    f"Anion SELFIES length: "
    f"min={anion_lengths.min()}, "
    f"mean={anion_lengths.mean():.2f}, "
    f"max={anion_lengths.max()}"
)


# ==============================================================================
# 20. RDKit FEATURES
# ==============================================================================

print()
print("Calculating RDKit descriptors...")
print(
    "This stage can take some time for the complete dataset."
)


def calculate_rdkit_features(
    smiles
):

    mol = Chem.MolFromSmiles(
        smiles
    )

    if mol is None:

        return np.zeros(
            32,
            dtype=np.float32
        )

    features = [

        Descriptors.MolWt(mol),

        Descriptors.MolLogP(mol),

        Descriptors.TPSA(mol),

        Descriptors.MolMR(mol),

        Descriptors.HeavyAtomCount(mol),

        Descriptors.NumHAcceptors(mol),

        Descriptors.NumHDonors(mol),

        Descriptors.NumRotatableBonds(mol),

        Descriptors.FractionCSP3(mol),

        Descriptors.RingCount(mol),

        Descriptors.NumAromaticRings(mol),

        Descriptors.NumAliphaticRings(mol),

        rdMolDescriptors.CalcNumHeteroatoms(mol),

        rdMolDescriptors.CalcNumAmideBonds(mol),

        rdMolDescriptors.CalcNumSpiroAtoms(mol),

        rdMolDescriptors.CalcNumBridgeheadAtoms(mol),

        rdMolDescriptors.CalcNumSaturatedRings(mol),

        rdMolDescriptors.CalcNumAliphaticHeterocycles(mol),

        rdMolDescriptors.CalcNumAromaticHeterocycles(mol),

        rdMolDescriptors.CalcNumSaturatedHeterocycles(mol),

        rdMolDescriptors.CalcFractionCSP3(mol),

        rdMolDescriptors.CalcNumLipinskiHBA(mol),

        rdMolDescriptors.CalcNumLipinskiHBD(mol),

        Descriptors.MolWt(mol) / max(
            Descriptors.HeavyAtomCount(mol),
            1
        ),

        Descriptors.TPSA(mol) / max(
            Descriptors.MolWt(mol),
            1.0
        ),

        Descriptors.MolLogP(mol),

        Descriptors.HeavyAtomCount(mol),

        mol.GetNumAtoms(),

        mol.GetNumBonds(),

        mol.GetRingInfo().NumRings(),

        sum(
            1
            for atom in mol.GetAtoms()
            if atom.GetIsAromatic()
        ),

        sum(
            1
            for atom in mol.GetAtoms()
            if atom.GetFormalCharge() != 0
        )
    ]

    return np.nan_to_num(
        np.asarray(
            features,
            dtype=np.float32
        ),
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )


def calculate_charge_features(
    smiles
):

    mol = Chem.MolFromSmiles(
        smiles
    )

    if mol is None:

        return np.zeros(
            12,
            dtype=np.float32
        )

    formal_charge = sum(
        atom.GetFormalCharge()
        for atom in mol.GetAtoms()
    )

    positive_atoms = sum(
        1
        for atom in mol.GetAtoms()
        if atom.GetFormalCharge() > 0
    )

    negative_atoms = sum(
        1
        for atom in mol.GetAtoms()
        if atom.GetFormalCharge() < 0
    )

    hbd = Lipinski.NumHDonors(mol)
    hba = Lipinski.NumHAcceptors(mol)

    total_atoms = mol.GetNumAtoms()

    charge_features = [

        formal_charge,

        abs(formal_charge),

        positive_atoms,

        negative_atoms,

        hbd,

        hba,

        total_atoms,

        positive_atoms / max(
            total_atoms,
            1
        ),

        negative_atoms / max(
            total_atoms,
            1
        ),

        float(
            formal_charge > 0
        ),

        float(
            formal_charge < 0
        ),

        float(
            formal_charge == 0
        )
    ]

    return np.asarray(
        charge_features,
        dtype=np.float32
    )


# ==============================================================================
# 21. CALCULATE CATION FEATURES
# ==============================================================================

cation_chemical = []
cation_charge = []


for smiles in tqdm(
    cation_smiles,
    desc="Cation chemical features",
    unit="mol"
):

    cation_chemical.append(
        calculate_rdkit_features(
            smiles
        )
    )

    cation_charge.append(
        calculate_charge_features(
            smiles
        )
    )


# ==============================================================================
# 22. CALCULATE ANION FEATURES
# ==============================================================================

anion_chemical = []
anion_charge = []


for smiles in tqdm(
    anion_smiles,
    desc="Anion chemical features",
    unit="mol"
):

    anion_chemical.append(
        calculate_rdkit_features(
            smiles
        )
    )

    anion_charge.append(
        calculate_charge_features(
            smiles
        )
    )


cation_chemical = np.asarray(
    cation_chemical,
    dtype=np.float32
)

anion_chemical = np.asarray(
    anion_chemical,
    dtype=np.float32
)

cation_charge = np.asarray(
    cation_charge,
    dtype=np.float32
)

anion_charge = np.asarray(
    anion_charge,
    dtype=np.float32
)


print()
print(
    f"Base chemical feature dimension: "
    f"{cation_chemical.shape[1]}"
)

print(
    f"Base charge feature dimension: "
    f"{cation_charge.shape[1]}"
)


# ==============================================================================
# 23. COMBINE CATION + ANION FEATURES
# ==============================================================================

chemical_features = np.concatenate(
    [
        cation_chemical,
        anion_chemical,
        np.abs(
            cation_chemical -
            anion_chemical
        ),
        cation_chemical *
        anion_chemical
    ],
    axis=1
)


charge_features = np.concatenate(
    [
        cation_charge,
        anion_charge,
        np.abs(
            cation_charge -
            anion_charge
        ),
        cation_charge *
        anion_charge
    ],
    axis=1
)


print(
    f"Combined chemical feature dimension: "
    f"{chemical_features.shape[1]}"
)

print(
    f"Combined charge feature dimension: "
    f"{charge_features.shape[1]}"
)


# ==============================================================================
# 24. PROPERTY MATRIX
# ==============================================================================

property_matrix = np.column_stack(
    [
        df[
            resolved_properties[name]
        ].values
        for name in PROPERTY_COLUMNS
    ]
).astype(
    np.float32
)


# ==============================================================================
# 25. FIT SCALERS USING TRAINING DATA ONLY
# ==============================================================================

print()
print(
    "Fitting scalers using TRAINING DATA only..."
)


chemical_scaler = StandardScaler()

charge_scaler = StandardScaler()

property_scaler = StandardScaler()


chemical_scaler.fit(
    chemical_features[
        train_idx
    ]
)

charge_scaler.fit(
    charge_features[
        train_idx
    ]
)

property_scaler.fit(
    property_matrix[
        train_idx
    ]
)


chemical_features_scaled = (
    chemical_scaler.transform(
        chemical_features
    )
    .astype(np.float32)
)


charge_features_scaled = (
    charge_scaler.transform(
        charge_features
    )
    .astype(np.float32)
)


property_matrix_scaled = (
    property_scaler.transform(
        property_matrix
    )
    .astype(np.float32)
)


# ==============================================================================
# 26. DATASET
# ==============================================================================

class IonicLiquidDataset(
    Dataset
):

    def __init__(
        self,
        indices
    ):

        self.indices = np.asarray(
            indices,
            dtype=np.int64
        )

    def __len__(self):

        return len(
            self.indices
        )

    def __getitem__(
        self,
        idx
    ):

        real_idx = self.indices[idx]

        return {

            "cation": torch.tensor(
                cation_token_ids[real_idx],
                dtype=torch.long
            ),

            "anion": torch.tensor(
                anion_token_ids[real_idx],
                dtype=torch.long
            ),

            "chemical": torch.tensor(
                chemical_features_scaled[
                    real_idx
                ],
                dtype=torch.float32
            ),

            "charge": torch.tensor(
                charge_features_scaled[
                    real_idx
                ],
                dtype=torch.float32
            ),

            "properties": torch.tensor(
                property_matrix_scaled[
                    real_idx
                ],
                dtype=torch.float32
            ),

            "index": int(real_idx)
        }


# ==============================================================================
# 27. DYNAMIC PADDING
# ==============================================================================

def pad_sequences(
    sequences,
    pad_value=PAD_ID
):

    max_len = max(
        len(x)
        for x in sequences
    )

    output = torch.full(
        (
            len(sequences),
            max_len
        ),
        pad_value,
        dtype=torch.long
    )

    for i, seq in enumerate(
        sequences
    ):

        output[
            i,
            :len(seq)
        ] = seq

    return output


def collate_ionic_liquids(
    batch
):

    cation = pad_sequences(
        [
            item["cation"]
            for item in batch
        ]
    )

    anion = pad_sequences(
        [
            item["anion"]
            for item in batch
        ]
    )

    chemical = torch.stack(
        [
            item["chemical"]
            for item in batch
        ]
    )

    charge = torch.stack(
        [
            item["charge"]
            for item in batch
        ]
    )

    properties = torch.stack(
        [
            item["properties"]
            for item in batch
        ]
    )

    indices = torch.tensor(
        [
            item["index"]
            for item in batch
        ],
        dtype=torch.long
    )

    return {

        "cation": cation,

        "anion": anion,

        "chemical": chemical,

        "charge": charge,

        "properties": properties,

        "index": indices
    }


# ==============================================================================
# 28. DATALOADERS
# ==============================================================================

train_dataset = IonicLiquidDataset(
    train_idx
)

val_dataset = IonicLiquidDataset(
    val_idx
)

test_dataset = IonicLiquidDataset(
    test_idx
)


train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=PIN_MEMORY,
    collate_fn=collate_ionic_liquids,
    drop_last=True,
    persistent_workers=(
        NUM_WORKERS > 0
    )
)


val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=PIN_MEMORY,
    collate_fn=collate_ionic_liquids,
    drop_last=False,
    persistent_workers=(
        NUM_WORKERS > 0
    )
)


test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=PIN_MEMORY,
    collate_fn=collate_ionic_liquids,
    drop_last=False,
    persistent_workers=(
        NUM_WORKERS > 0
    )
)


print()
print("DataLoader:")

print(
    f"Train batches: {len(train_loader):,}"
)

print(
    f"Val batches  : {len(val_loader):,}"
)

print(
    f"Test batches : {len(test_loader):,}"
)


# ==============================================================================
# 29. POSITIONAL ENCODING
# ==============================================================================

class PositionalEncoding(
    nn.Module
):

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

        pe[
            :,
            0::2
        ] = torch.sin(
            position * div_term
        )

        pe[
            :,
            1::2
        ] = torch.cos(
            position * div_term
        )

        pe = pe.unsqueeze(0)

        self.register_buffer(
            "pe",
            pe
        )

    def forward(
        self,
        x
    ):

        return (
            x +
            self.pe[
                :,
                :x.size(1)
            ]
        )


# ==============================================================================
# 30. TRANSFORMER ION ENCODER
# ==============================================================================

class IonTransformerEncoder(
    nn.Module
):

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

        encoder_layer = (
            nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=ff_dim,
                dropout=dropout,
                batch_first=True,
                norm_first=True,
                activation="gelu"
            )
        )

        self.encoder = (
            nn.TransformerEncoder(
                encoder_layer,
                num_layers=num_layers
            )
        )

        self.norm = nn.LayerNorm(
            d_model
        )

    def forward(
        self,
        tokens
    ):

        padding_mask = (
            tokens == PAD_ID
        )

        x = self.embedding(
            tokens
        )

        x = self.position(
            x
        )

        x = self.encoder(
            x,
            src_key_padding_mask=padding_mask
        )

        x = self.norm(
            x
        )

        return x, padding_mask


# ==============================================================================
# 31. BIDIRECTIONAL CROSS-ATTENTION
# ==============================================================================

class BidirectionalCrossAttention(
    nn.Module
):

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

        self.norm_cat = nn.LayerNorm(
            d_model
        )

        self.norm_anion = nn.LayerNorm(
            d_model
        )

        self.fusion = nn.Sequential(

            nn.Linear(
                d_model * 2,
                d_model
            ),

            nn.GELU(),

            nn.LayerNorm(
                d_model
            )
        )

    def forward(
        self,
        cat,
        anion,
        cat_mask,
        anion_mask
    ):

        cat_context, _ = (
            self.cat_to_anion(
                query=cat,
                key=anion,
                value=anion,
                key_padding_mask=anion_mask
            )
        )

        anion_context, _ = (
            self.anion_to_cat(
                query=anion,
                key=cat,
                value=cat,
                key_padding_mask=cat_mask
            )
        )

        cat_out = self.norm_cat(
            cat +
            cat_context
        )

        anion_out = self.norm_anion(
            anion +
            anion_context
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
            [
                cat_pool,
                anion_pool
            ],
            dim=-1
        )

        return self.fusion(
            pair
        )


# ==============================================================================
# 32. MASKED MEAN
# ==============================================================================

def masked_mean(
    x,
    mask
):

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


# ==============================================================================
# 33. CHEMICAL / CHARGE MLP
# ==============================================================================

class ChemicalChargeEncoder(
    nn.Module
):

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

            nn.LayerNorm(
                128
            ),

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

            nn.LayerNorm(
                64
            ),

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

            nn.LayerNorm(
                output_dim
            )
        )

    def forward(
        self,
        chemical,
        charge
    ):

        c = self.chemical_mlp(
            chemical
        )

        q = self.charge_mlp(
            charge
        )

        return self.output(
            torch.cat(
                [
                    c,
                    q
                ],
                dim=-1
            )
        )


# ==============================================================================
# 34. PROPERTY ENCODER
# ==============================================================================

class PropertyEncoder(
    nn.Module
):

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

            nn.LayerNorm(
                64
            ),

            nn.Linear(
                64,
                output_dim
            ),

            nn.GELU(),

            nn.LayerNorm(
                output_dim
            )
        )

    def forward(
        self,
        properties
    ):

        return self.encoder(
            properties
        )


# ==============================================================================
# 35. PAIR-LATENT MODEL
# ==============================================================================

class PairLatentVAE(
    nn.Module
):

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

        # --------------------------------------------------
        # Separate cation encoder
        # --------------------------------------------------

        self.cation_encoder = (
            IonTransformerEncoder(
                vocab_size,
                d_model,
                n_heads,
                encoder_layers,
                ff_dim,
                dropout
            )
        )

        # --------------------------------------------------
        # Separate anion encoder
        # --------------------------------------------------

        self.anion_encoder = (
            IonTransformerEncoder(
                vocab_size,
                d_model,
                n_heads,
                encoder_layers,
                ff_dim,
                dropout
            )
        )

        # --------------------------------------------------
        # Bidirectional cross-attention
        # --------------------------------------------------

        self.cross_attention = (
            BidirectionalCrossAttention(
                d_model,
                n_heads,
                dropout
            )
        )

        # --------------------------------------------------
        # Chemical + charge encoder
        # --------------------------------------------------

        self.chemical_charge = (
            ChemicalChargeEncoder(
                chemical_dim,
                charge_dim,
                output_dim=128
            )
        )

        # --------------------------------------------------
        # MLP Fusion
        #
        # pair interaction = 128
        # chemical/charge = 128
        #
        # total = 256
        #
        # output = 256D
        # --------------------------------------------------

        self.mlp_fusion = nn.Sequential(

            nn.Linear(
                256,
                384
            ),

            nn.GELU(),

            nn.LayerNorm(
                384
            ),

            nn.Dropout(
                dropout
            ),

            nn.Linear(
                384,
                256
            ),

            nn.GELU(),

            nn.LayerNorm(
                256
            )
        )

        # --------------------------------------------------
        # Property encoder
        #
        # 14 properties -> 128D
        # --------------------------------------------------

        self.property_encoder = (
            PropertyEncoder(
                num_properties,
                128
            )
        )

        # --------------------------------------------------
        # Property Fusion / Alignment
        #
        # 256D molecular representation
        # +
        # 128D property representation
        #
        # -> 128D property-aligned representation
        # --------------------------------------------------

        self.property_fusion = nn.Sequential(

            nn.Linear(
                256 + 128,
                256
            ),

            nn.GELU(),

            nn.LayerNorm(
                256
            ),

            nn.Dropout(
                dropout
            ),

            nn.Linear(
                256,
                128
            ),

            nn.GELU(),

            nn.LayerNorm(
                128
            )
        )

        # --------------------------------------------------
        # VAE input
        #
        # 256D molecular representation
        # +
        # 128D property-aligned representation
        #
        # = 384D
        # --------------------------------------------------

        self.vae_input = nn.Sequential(

            nn.Linear(
                256 + 128,
                256
            ),

            nn.GELU(),

            nn.LayerNorm(
                256
            )
        )

        # --------------------------------------------------
        # VAE mean / log variance
        # --------------------------------------------------

        self.fc_mu = nn.Linear(
            256,
            latent_dim
        )

        self.fc_logvar = nn.Linear(
            256,
            latent_dim
        )

        # --------------------------------------------------
        # Property prediction
        # --------------------------------------------------

        self.property_head = nn.Sequential(

            nn.Linear(
                latent_dim,
                128
            ),

            nn.GELU(),

            nn.LayerNorm(
                128
            ),

            nn.Linear(
                128,
                num_properties
            )
        )

        # --------------------------------------------------
        # InfoNCE projection heads
        # --------------------------------------------------

        self.z_projection = nn.Sequential(

            nn.Linear(
                latent_dim,
                64
            ),

            nn.GELU(),

            nn.Linear(
                64,
                64
            )
        )

        self.property_projection = nn.Sequential(

            nn.Linear(
                128,
                64
            ),

            nn.GELU(),

            nn.Linear(
                64,
                64
            )
        )

        # --------------------------------------------------
        # SELFIES decoders
        # --------------------------------------------------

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

        self.decoder_position = (
            PositionalEncoding(
                d_model
            )
        )

        self.cation_output = nn.Linear(
            d_model,
            vocab_size
        )

        self.anion_output = nn.Linear(
            d_model,
            vocab_size
        )

        # --------------------------------------------------
        # Latent -> decoder memory
        # --------------------------------------------------

        self.latent_to_memory = nn.Sequential(

            nn.Linear(
                latent_dim,
                d_model
            ),

            nn.GELU(),

            nn.LayerNorm(
                d_model
            )
        )

    # ==================================================================
    # REPARAMETERIZATION
    # ==================================================================

    def reparameterize(
        self,
        mu,
        logvar
    ):

        logvar = torch.clamp(
            logvar,
            min=-10.0,
            max=10.0
        )

        std = torch.exp(
            0.5 * logvar
        )

        eps = torch.randn_like(
            std
        )

        return (
            mu +
            eps * std
        )

    # ==================================================================
    # FORWARD
    # ==================================================================

    def forward(
        self,
        cation,
        anion,
        chemical,
        charge,
        properties,
        decode=True
    ):

        # --------------------------------------------------------------
        # 1. Separate Transformer encoders
        # --------------------------------------------------------------

        cat_h, cat_mask = (
            self.cation_encoder(
                cation
            )
        )

        an_h, an_mask = (
            self.anion_encoder(
                anion
            )
        )

        # --------------------------------------------------------------
        # 2. Bidirectional cross-attention
        # --------------------------------------------------------------

        pair_interaction = (
            self.cross_attention(
                cat_h,
                an_h,
                cat_mask,
                an_mask
            )
        )

        # --------------------------------------------------------------
        # 3. Chemical + charge representation
        # --------------------------------------------------------------

        chem_repr = (
            self.chemical_charge(
                chemical,
                charge
            )
        )

        # --------------------------------------------------------------
        # 4. MLP fusion
        #
        # pair interaction 128
        # chemical/charge 128
        # ------------------
        # 256D
        # --------------------------------------------------------------

        molecular_256 = (
            self.mlp_fusion(
                torch.cat(
                    [
                        pair_interaction,
                        chem_repr
                    ],
                    dim=-1
                )
            )
        )

        # --------------------------------------------------------------
        # 5. Property representation
        #
        # 14 -> 128D
        # --------------------------------------------------------------

        property_128 = (
            self.property_encoder(
                properties
            )
        )

        # --------------------------------------------------------------
        # 6. Property-aligned representation
        #
        # 256 + 128 -> 128
        # --------------------------------------------------------------

        property_aligned_128 = (
            self.property_fusion(
                torch.cat(
                    [
                        molecular_256,
                        property_128
                    ],
                    dim=-1
                )
            )
        )

        # --------------------------------------------------------------
        # 7. VAE input
        #
        # 256 + 128 = 384D
        # --------------------------------------------------------------

        vae_representation = (
            self.vae_input(
                torch.cat(
                    [
                        molecular_256,
                        property_aligned_128
                    ],
                    dim=-1
                )
            )
        )

        # --------------------------------------------------------------
        # 8. VAE bottleneck
        # --------------------------------------------------------------

        mu = self.fc_mu(
            vae_representation
        )

        logvar = self.fc_logvar(
            vae_representation
        )

        z = self.reparameterize(
            mu,
            logvar
        )

        # --------------------------------------------------------------
        # 9. Property prediction
        # --------------------------------------------------------------

        property_prediction = (
            self.property_head(z)
        )

        # --------------------------------------------------------------
        # 10. InfoNCE projections
        # --------------------------------------------------------------

        z_projection = (
            self.z_projection(z)
        )

        property_projection = (
            self.property_projection(
                property_128
            )
        )

        outputs = {

            "molecular_256":
                molecular_256,

            "property_128":
                property_128,

            "property_aligned_128":
                property_aligned_128,

            "vae_representation":
                vae_representation,

            "mu":
                mu,

            "logvar":
                logvar,

            "z":
                z,

            "property_prediction":
                property_prediction,

            "z_projection":
                z_projection,

            "property_projection":
                property_projection
        }

        if decode:

            # ----------------------------------------------------------
            # Decoder memory
            # ----------------------------------------------------------

            memory = self.latent_to_memory(
                z
            ).unsqueeze(1)

            # ----------------------------------------------------------
            # Cation teacher forcing
            # ----------------------------------------------------------

            cat_input = cation[:, :-1]

            cat_target = cation[:, 1:]

            cat_emb = self.decoder_embedding(
                cat_input
            )

            cat_emb = self.decoder_position(
                cat_emb
            )

            cat_len = cat_input.size(1)

            cat_causal = torch.triu(
                torch.ones(
                    cat_len,
                    cat_len,
                    device=cation.device,
                    dtype=torch.bool
                ),
                diagonal=1
            )

            cat_decoded = (
                self.cation_decoder(
                    cat_emb,
                    memory,
                    tgt_mask=cat_causal
                )
            )

            cat_logits = (
                self.cation_output(
                    cat_decoded
                )
            )

            # ----------------------------------------------------------
            # Anion teacher forcing
            # ----------------------------------------------------------

            an_input = anion[:, :-1]

            an_target = anion[:, 1:]

            an_emb = self.decoder_embedding(
                an_input
            )

            an_emb = self.decoder_position(
                an_emb
            )

            an_len = an_input.size(1)

            an_causal = torch.triu(
                torch.ones(
                    an_len,
                    an_len,
                    device=anion.device,
                    dtype=torch.bool
                ),
                diagonal=1
            )

            an_decoded = (
                self.anion_decoder(
                    an_emb,
                    memory,
                    tgt_mask=an_causal
                )
            )

            an_logits = (
                self.anion_output(
                    an_decoded
                )
            )

            outputs[
                "cation_logits"
            ] = cat_logits

            outputs[
                "anion_logits"
            ] = an_logits

            outputs[
                "cation_target"
            ] = cat_target

            outputs[
                "anion_target"
            ] = an_target

        return outputs


# ==============================================================================
# 36. LOSS FUNCTIONS
# ==============================================================================

def reconstruction_loss(
    logits,
    target
):

    vocab_size = logits.size(-1)

    return F.cross_entropy(
        logits.reshape(
            -1,
            vocab_size
        ),
        target.reshape(
            -1
        ),
        ignore_index=PAD_ID
    )


# ==============================================================================
# 37. PROPERTY LOSS
# ==============================================================================

def property_prediction_loss(
    prediction,
    target
):

    return F.mse_loss(
        prediction.float(),
        target.float()
    )


# ==============================================================================
# 38. KL LOSS
# ==============================================================================

def kl_loss(
    mu,
    logvar
):

    mu = mu.float()

    logvar = logvar.float()

    logvar = torch.clamp(
        logvar,
        -10.0,
        10.0
    )

    loss = -0.5 * (
        1.0 +
        logvar -
        mu.pow(2) -
        logvar.exp()
    )

    return loss.mean()



def normalized_distance_matrix(
    x
):

    x = x.float()

    x = F.normalize(
        x,
        dim=-1
    )

    similarity = (
        x @ x.T
    )

    distance = (
        1.0 -
        similarity
    )

    return distance



def property_geometry_loss(
    z,
    properties
):

    z_fp32 = z.float()

    properties_fp32 = (
        properties.float()
    )

    z_distance = (
        normalized_distance_matrix(
            z_fp32
        )
    )

    property_distance = (
        normalized_distance_matrix(
            properties_fp32
        )
    )

    return F.smooth_l1_loss(
        z_distance,
        property_distance
    )



def property_neighbor_loss(
    z,
    properties,
    k=8,
    temperature=0.20
):

    batch_size = z.size(0)

    if batch_size <= k:

        return torch.zeros(
            (),
            device=z.device,
            dtype=torch.float32
        )

    # --------------------------------------------------------------
    # Force FP32
    # --------------------------------------------------------------

    z_fp32 = z.float()

    properties_fp32 = (
        properties.float()
    )

    # --------------------------------------------------------------
    # Normalize
    # --------------------------------------------------------------

    z_norm = F.normalize(
        z_fp32,
        dim=-1
    )

    p_norm = F.normalize(
        properties_fp32,
        dim=-1
    )

    # --------------------------------------------------------------
    # Pairwise similarity
    # --------------------------------------------------------------

    property_similarity = (
        p_norm @ p_norm.T
    )

    z_similarity = (
        z_norm @ z_norm.T
    )

    # --------------------------------------------------------------
    # Remove self similarity
    #
    # Safe FP32 sentinel.
    # --------------------------------------------------------------

    eye = torch.eye(
        batch_size,
        device=z.device,
        dtype=torch.bool
    )

    property_similarity = (
        property_similarity.masked_fill(
            eye,
            -1e4
        )
    )

    # --------------------------------------------------------------
    # Nearest property neighbors
    # --------------------------------------------------------------

    k = min(
        k,
        batch_size - 1
    )

    _, neighbor_indices = torch.topk(
        property_similarity,
        k=k,
        dim=1
    )

    # --------------------------------------------------------------
    # Corresponding latent similarities
    # --------------------------------------------------------------

    neighbor_z_similarity = (
        torch.gather(
            z_similarity,
            1,
            neighbor_indices
        )
    )

    # --------------------------------------------------------------
    # Encourage property neighbors to remain
    # close in latent space.
    # --------------------------------------------------------------

    loss = (
        1.0 -
        neighbor_z_similarity
    ).mean()

    return loss



def info_nce_loss(
    z_projection,
    property_projection,
    temperature=0.07
):

    z_projection = (
        F.normalize(
            z_projection.float(),
            dim=-1
        )
    )

    property_projection = (
        F.normalize(
            property_projection.float(),
            dim=-1
        )
    )

    logits = (
        z_projection @
        property_projection.T
    )

    logits = (
        logits /
        temperature
    )

    labels = torch.arange(
        logits.size(0),
        device=logits.device
    )

    loss_z_to_property = (
        F.cross_entropy(
            logits,
            labels
        )
    )

    loss_property_to_z = (
        F.cross_entropy(
            logits.T,
            labels
        )
    )

    return (
        loss_z_to_property +
        loss_property_to_z
    ) / 2.0


# ==============================================================================
# 43. COMPLETE LOSS
# ==============================================================================

def calculate_losses(
    outputs,
    batch,
    beta
):

    # --------------------------------------------------------------
    # Reconstruction
    # --------------------------------------------------------------

    cat_recon = reconstruction_loss(
        outputs["cation_logits"],
        outputs["cation_target"]
    )

    an_recon = reconstruction_loss(
        outputs["anion_logits"],
        outputs["anion_target"]
    )

    recon_loss = (
        cat_recon +
        an_recon
    ) / 2.0

    # --------------------------------------------------------------
    # Property prediction
    # --------------------------------------------------------------

    prop_loss = property_prediction_loss(
        outputs["property_prediction"],
        batch["properties"]
    )

    # --------------------------------------------------------------
    # Geometry
    # --------------------------------------------------------------

    geometry_loss = property_geometry_loss(
        outputs["z"],
        batch["properties"]
    )

    # --------------------------------------------------------------
    # Property neighbor
    # --------------------------------------------------------------

    neighbor_loss = property_neighbor_loss(
        outputs["z"],
        batch["properties"],
        k=PROPERTY_NEIGHBORS,
        temperature=PROPERTY_NEIGHBOR_TEMPERATURE
    )

    # --------------------------------------------------------------
    # InfoNCE
    # --------------------------------------------------------------

    infonce = info_nce_loss(
        outputs["z_projection"],
        outputs["property_projection"],
        temperature=INFO_NCE_TEMPERATURE
    )

    # --------------------------------------------------------------
    # KL
    # --------------------------------------------------------------

    kl = kl_loss(
        outputs["mu"],
        outputs["logvar"]
    )

    # --------------------------------------------------------------
    # Total
    # --------------------------------------------------------------

    total = (

        LAMBDA_RECON *
        recon_loss

        +

        LAMBDA_PROPERTY *
        prop_loss

        +

        LAMBDA_GEOMETRY *
        geometry_loss

        +

        LAMBDA_NEIGHBOR *
        neighbor_loss

        +

        LAMBDA_INFONCE *
        infonce

        +

        beta *
        kl
    )

    return {

        "total": total,

        "reconstruction": recon_loss,

        "property": prop_loss,

        "geometry": geometry_loss,

        "neighbor": neighbor_loss,

        "infonce": infonce,

        "kl": kl
    }


# ==============================================================================
# 44. TRAINING
# ==============================================================================

def train_one_epoch(
    model,
    loader,
    optimizer,
    scaler,
    beta,
    epoch
):

    model.train()

    running = {

        "total": 0.0,

        "reconstruction": 0.0,

        "property": 0.0,

        "geometry": 0.0,

        "neighbor": 0.0,

        "infonce": 0.0,

        "kl": 0.0
    }

    pbar = tqdm(
        loader,
        desc=f"Training {epoch}",
        unit="batch",
        leave=True
    )

    for batch in pbar:

        cation = batch[
            "cation"
        ].to(
            DEVICE,
            non_blocking=True
        )

        anion = batch[
            "anion"
        ].to(
            DEVICE,
            non_blocking=True
        )

        chemical = batch[
            "chemical"
        ].to(
            DEVICE,
            non_blocking=True
        )

        charge = batch[
            "charge"
        ].to(
            DEVICE,
            non_blocking=True
        )

        properties = batch[
            "properties"
        ].to(
            DEVICE,
            non_blocking=True
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        if AMP_ENABLED:

            with torch.autocast(
                device_type="cuda",
                dtype=AMP_DTYPE
            ):

                outputs = model(
                    cation,
                    anion,
                    chemical,
                    charge,
                    properties,
                    decode=True
                )

                losses = calculate_losses(
                    outputs,
                    {
                        "properties":
                            properties
                    },
                    beta
                )

        else:

            outputs = model(
                cation,
                anion,
                chemical,
                charge,
                properties,
                decode=True
            )

            losses = calculate_losses(
                outputs,
                {
                    "properties":
                        properties
                },
                beta
            )

        loss = losses["total"]

        if not torch.isfinite(loss):

            print(
                "\nWARNING: Non-finite loss detected."
            )

            print(
                {
                    k: float(v.detach().cpu())
                    for k, v in losses.items()
                }
            )

            raise RuntimeError(
                "Non-finite loss detected."
            )

        if AMP_ENABLED:

            scaler.scale(
                loss
            ).backward()

            scaler.unscale_(
                optimizer
            )

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                GRAD_CLIP
            )

            scaler.step(
                optimizer
            )

            scaler.update()

        else:

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                GRAD_CLIP
            )

            optimizer.step()

        batch_size = (
            cation.size(0)
        )

        for key in running:

            running[key] += (
                losses[key]
                .detach()
                .float()
                .item()
                *
                batch_size
            )

        current_count = (
            pbar.n + 1
        ) * batch_size

        pbar.set_postfix(
            loss=f"{loss.item():.4f}",
            prop=f"{losses['property'].item():.4f}",
            geo=f"{losses['geometry'].item():.4f}"
        )

    total_samples = (
        len(loader.dataset)
    )

    return {
        key:
        value / total_samples
        for key, value in running.items()
    }


# ==============================================================================
# 45. VALIDATION
# ==============================================================================

@torch.no_grad()
def validate_one_epoch(
    model,
    loader,
    beta,
    epoch
):

    model.eval()

    running = {

        "total": 0.0,

        "reconstruction": 0.0,

        "property": 0.0,

        "geometry": 0.0,

        "neighbor": 0.0,

        "infonce": 0.0,

        "kl": 0.0
    }

    pbar = tqdm(
        loader,
        desc=f"Validation {epoch}",
        unit="batch",
        leave=True
    )

    total_samples = 0

    for batch in pbar:

        cation = batch[
            "cation"
        ].to(
            DEVICE,
            non_blocking=True
        )

        anion = batch[
            "anion"
        ].to(
            DEVICE,
            non_blocking=True
        )

        chemical = batch[
            "chemical"
        ].to(
            DEVICE,
            non_blocking=True
        )

        charge = batch[
            "charge"
        ].to(
            DEVICE,
            non_blocking=True
        )

        properties = batch[
            "properties"
        ].to(
            DEVICE,
            non_blocking=True
        )

        if AMP_ENABLED:

            with torch.autocast(
                device_type="cuda",
                dtype=AMP_DTYPE
            ):

                outputs = model(
                    cation,
                    anion,
                    chemical,
                    charge,
                    properties,
                    decode=True
                )

                losses = calculate_losses(
                    outputs,
                    {
                        "properties":
                            properties
                    },
                    beta
                )

        else:

            outputs = model(
                cation,
                anion,
                chemical,
                charge,
                properties,
                decode=True
            )

            losses = calculate_losses(
                outputs,
                {
                    "properties":
                        properties
                },
                beta
            )

        batch_size = (
            cation.size(0)
        )

        total_samples += batch_size

        for key in running:

            running[key] += (
                losses[key]
                .detach()
                .float()
                .item()
                *
                batch_size
            )

        pbar.set_postfix(
            loss=f"{losses['total'].item():.4f}"
        )

    return {
        key:
        value / total_samples
        for key, value in running.items()
    }


# ==============================================================================
# 46. BUILD MODEL
# ==============================================================================

print()
print("=" * 80)
print("BUILDING MODEL")
print("=" * 80)


model = PairLatentVAE(

    vocab_size=len(vocab),

    chemical_dim=
        chemical_features_scaled.shape[1],

    charge_dim=
        charge_features_scaled.shape[1],

    d_model=D_MODEL,

    n_heads=N_HEADS,

    encoder_layers=ENCODER_LAYERS,

    ff_dim=FF_DIM,

    latent_dim=LATENT_DIM,

    dropout=DROPOUT,

    num_properties=len(
        PROPERTY_COLUMNS
    )
)


model = model.to(
    DEVICE
)


total_params, trainable_params = (
    count_parameters(model)
)


print(
    f"Chemical dimension : "
    f"{chemical_features_scaled.shape[1]}"
)

print(
    f"Charge dimension   : "
    f"{charge_features_scaled.shape[1]}"
)

print(
    f"Vocabulary size    : "
    f"{len(vocab)}"
)

print(
    f"Model dimension    : "
    f"{D_MODEL}"
)

print(
    f"Latent dimension   : "
    f"{LATENT_DIM}"
)

print(
    f"Total parameters   : "
    f"{total_params:,}"
)

print(
    f"Trainable params   : "
    f"{trainable_params:,}"
)


# ==============================================================================
# 47. OPTIMIZER
# ==============================================================================

optimizer = torch.optim.AdamW(

    model.parameters(),

    lr=LEARNING_RATE,

    weight_decay=WEIGHT_DECAY
)


scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(

    optimizer,

    mode="min",

    factor=0.5,

    patience=2
)


if AMP_ENABLED:

    scaler = torch.amp.GradScaler(
        "cuda"
    )

else:

    scaler = None


# ==============================================================================
# 48. TRAINING LOOP
# ==============================================================================

print()
print("=" * 80)
print("STARTING TRAINING")
print("=" * 80)


print(
    f"Training samples : {len(train_dataset):,}"
)

print(
    f"Batch size       : {BATCH_SIZE}"
)

print(
    f"Epochs           : {EPOCHS}"
)

print(
    f"Learning rate    : {LEARNING_RATE}"
)

print(
    f"AMP enabled      : {AMP_ENABLED}"
)

print(
    f"Device           : {DEVICE}"
)


history = []

best_val_loss = float(
    "inf"
)

best_state = None

epochs_without_improvement = 0


for epoch in range(
    1,
    EPOCHS + 1
):

    # --------------------------------------------------------------
    # KL warm-up
    # --------------------------------------------------------------

    beta = min(
        BETA_MAX,
        BETA_MAX *
        epoch /
        10.0
    )

    print()
    print("-" * 80)

    print(
        f"EPOCH {epoch}/{EPOCHS} "
        f"(KL beta={beta:.4f})"
    )

    print("-" * 80)

    epoch_start = time.time()

    # --------------------------------------------------------------
    # Training
    # --------------------------------------------------------------

    train_losses = train_one_epoch(

        model,

        train_loader,

        optimizer,

        scaler,

        beta,

        epoch
    )

    # --------------------------------------------------------------
    # Validation
    # --------------------------------------------------------------

    val_losses = validate_one_epoch(

        model,

        val_loader,

        beta,

        epoch
    )

    # --------------------------------------------------------------
    # Scheduler
    # --------------------------------------------------------------

    scheduler.step(
        val_losses["total"]
    )

    current_lr = (
        optimizer.param_groups[0]["lr"]
    )

    epoch_time = (
        time.time() -
        epoch_start
    )

    # --------------------------------------------------------------
    # Print results
    # --------------------------------------------------------------

    print()

    print(
        f"Epoch {epoch} completed "
        f"in {epoch_time / 60:.2f} min"
    )

    print(
        f"Train total : "
        f"{train_losses['total']:.6f}"
    )

    print(
        f"Val total   : "
        f"{val_losses['total']:.6f}"
    )

    print(
        f"Train recon : "
        f"{train_losses['reconstruction']:.6f}"
    )

    print(
        f"Val recon   : "
        f"{val_losses['reconstruction']:.6f}"
    )

    print(
        f"Train prop  : "
        f"{train_losses['property']:.6f}"
    )

    print(
        f"Val prop    : "
        f"{val_losses['property']:.6f}"
    )

    print(
        f"Train geo   : "
        f"{train_losses['geometry']:.6f}"
    )

    print(
        f"Val geo     : "
        f"{val_losses['geometry']:.6f}"
    )

    print(
        f"Learning rate: "
        f"{current_lr:.7f}"
    )

    # --------------------------------------------------------------
    # History
    # --------------------------------------------------------------

    row = {

        "epoch": epoch,

        "beta": beta,

        "lr": current_lr,

        "train_total":
            train_losses["total"],

        "val_total":
            val_losses["total"],

        "train_reconstruction":
            train_losses["reconstruction"],

        "val_reconstruction":
            val_losses["reconstruction"],

        "train_property":
            train_losses["property"],

        "val_property":
            val_losses["property"],

        "train_geometry":
            train_losses["geometry"],

        "val_geometry":
            val_losses["geometry"],

        "train_neighbor":
            train_losses["neighbor"],

        "val_neighbor":
            val_losses["neighbor"],

        "train_infonce":
            train_losses["infonce"],

        "val_infonce":
            val_losses["infonce"],

        "train_kl":
            train_losses["kl"],

        "val_kl":
            val_losses["kl"]
    }

    history.append(
        row
    )

    pd.DataFrame(
        history
    ).to_csv(
        os.path.join(
            OUTPUT_DIR,
            "training_history.csv"
        ),
        index=False
    )

    # --------------------------------------------------------------
    # Best model
    # --------------------------------------------------------------

    if val_losses["total"] < best_val_loss:

        best_val_loss = (
            val_losses["total"]
        )

        best_state = copy.deepcopy(
            model.state_dict()
        )

        torch.save(
            {
                "model_state_dict":
                    best_state,

                "epoch":
                    epoch,

                "val_loss":
                    best_val_loss,

                "vocab":
                    vocab,

                "property_columns":
                    PROPERTY_COLUMNS
            },
            os.path.join(
                OUTPUT_DIR,
                "best_model.pt"
            )
        )

        epochs_without_improvement = 0

        print(
            "✓ New best model saved."
        )

    else:

        epochs_without_improvement += 1

        print(
            f"No improvement: "
            f"{epochs_without_improvement}/"
            f"{PATIENCE}"
        )

    # --------------------------------------------------------------
    # Early stopping
    # --------------------------------------------------------------

    if epochs_without_improvement >= PATIENCE:

        print()
        print(
            "Early stopping triggered."
        )

        break


# ==============================================================================
# 49. LOAD BEST MODEL
# ==============================================================================

if best_state is not None:

    model.load_state_dict(
        best_state
    )


print()
print("=" * 80)
print("TRAINING FINISHED")
print("=" * 80)

print(
    f"Best validation loss: "
    f"{best_val_loss:.6f}"
)


# ==============================================================================
# 50. SAVE FINAL MODEL
# ==============================================================================

torch.save(

    {
        "model_state_dict":
            model.state_dict(),

        "vocab":
            vocab,

        "token_to_id":
            token_to_id,

        "property_columns":
            PROPERTY_COLUMNS,

        "chemical_dim":
            chemical_features_scaled.shape[1],

        "charge_dim":
            charge_features_scaled.shape[1],

        "latent_dim":
            LATENT_DIM,

        "d_model":
            D_MODEL
    },

    os.path.join(
        OUTPUT_DIR,
        "pair_latent_v3_2_final.pt"
    )
)


# ==============================================================================
# 51. LATENT EXTRACTION
# ==============================================================================

@torch.no_grad()
def extract_latents(
    model,
    loader,
    description
):

    model.eval()

    all_z = []
    all_mu = []
    all_properties = []
    all_indices = []

    pbar = tqdm(
        loader,
        desc=description,
        unit="batch"
    )

    for batch in pbar:

        cation = batch[
            "cation"
        ].to(
            DEVICE,
            non_blocking=True
        )

        anion = batch[
            "anion"
        ].to(
            DEVICE,
            non_blocking=True
        )

        chemical = batch[
            "chemical"
        ].to(
            DEVICE,
            non_blocking=True
        )

        charge = batch[
            "charge"
        ].to(
            DEVICE,
            non_blocking=True
        )

        properties = batch[
            "properties"
        ].to(
            DEVICE,
            non_blocking=True
        )

        if AMP_ENABLED:

            with torch.autocast(
                device_type="cuda",
                dtype=AMP_DTYPE
            ):

                outputs = model(
                    cation,
                    anion,
                    chemical,
                    charge,
                    properties,
                    decode=False
                )

        else:

            outputs = model(
                cation,
                anion,
                chemical,
                charge,
                properties,
                decode=False
            )

        all_z.append(
            outputs["z"]
            .float()
            .cpu()
            .numpy()
        )

        all_mu.append(
            outputs["mu"]
            .float()
            .cpu()
            .numpy()
        )

        all_properties.append(
            properties
            .float()
            .cpu()
            .numpy()
        )

        all_indices.append(
            batch["index"]
            .cpu()
            .numpy()
        )

    return (

        np.concatenate(
            all_z,
            axis=0
        ),

        np.concatenate(
            all_mu,
            axis=0
        ),

        np.concatenate(
            all_properties,
            axis=0
        ),

        np.concatenate(
            all_indices,
            axis=0
        )
    )


print()
print("=" * 80)
print("EXTRACTING LATENT REPRESENTATIONS")
print("=" * 80)


train_z, train_mu, train_properties, train_indices = (
    extract_latents(
        model,
        train_loader,
        "Train latent extraction"
    )
)


val_z, val_mu, val_properties, val_indices = (
    extract_latents(
        model,
        val_loader,
        "Validation latent extraction"
    )
)


test_z, test_mu, test_properties, test_indices = (
    extract_latents(
        model,
        test_loader,
        "Test latent extraction"
    )
)


# ==============================================================================
# 52. SAVE LATENTS
# ==============================================================================

np.savez_compressed(

    os.path.join(
        OUTPUT_DIR,
        "latent_representations.npz"
    ),

    train_z=train_z,

    val_z=val_z,

    test_z=test_z,

    train_mu=train_mu,

    val_mu=val_mu,

    test_mu=test_mu,

    train_properties=train_properties,

    val_properties=val_properties,

    test_properties=test_properties,

    train_indices=train_indices,

    val_indices=val_indices,

    test_indices=test_indices
)


# ==============================================================================
# 53. PROPERTY R2
# ==============================================================================

def evaluate_property_r2(
    model,
    loader
):

    model.eval()

    predictions = []
    actual = []

    pbar = tqdm(
        loader,
        desc="Property prediction evaluation",
        unit="batch"
    )

    with torch.no_grad():

        for batch in pbar:

            cation = batch[
                "cation"
            ].to(
                DEVICE,
                non_blocking=True
            )

            anion = batch[
                "anion"
            ].to(
                DEVICE,
                non_blocking=True
            )

            chemical = batch[
                "chemical"
            ].to(
                DEVICE,
                non_blocking=True
            )

            charge = batch[
                "charge"
            ].to(
                DEVICE,
                non_blocking=True
            )

            properties = batch[
                "properties"
            ].to(
                DEVICE,
                non_blocking=True
            )

            if AMP_ENABLED:

                with torch.autocast(
                    device_type="cuda",
                    dtype=AMP_DTYPE
                ):

                    outputs = model(
                        cation,
                        anion,
                        chemical,
                        charge,
                        properties,
                        decode=False
                    )

            else:

                outputs = model(
                    cation,
                    anion,
                    chemical,
                    charge,
                    properties,
                    decode=False
                )

            predictions.append(
                outputs[
                    "property_prediction"
                ]
                .float()
                .cpu()
                .numpy()
            )

            actual.append(
                properties
                .float()
                .cpu()
                .numpy()
            )

    predictions = np.concatenate(
        predictions,
        axis=0
    )

    actual = np.concatenate(
        actual,
        axis=0
    )

    results = {}

    for i, name in enumerate(
        PROPERTY_COLUMNS
    ):

        try:

            r2 = r2_score(
                actual[:, i],
                predictions[:, i]
            )

            rmse = np.sqrt(
                mean_squared_error(
                    actual[:, i],
                    predictions[:, i]
                )
            )

            mae = mean_absolute_error(
                actual[:, i],
                predictions[:, i]
            )

        except Exception:

            r2 = np.nan
            rmse = np.nan
            mae = np.nan

        results[name] = {

            "R2": r2,

            "RMSE_scaled": rmse,

            "MAE_scaled": mae
        }

    return results


print()
print("=" * 80)
print("PROPERTY R2 EVALUATION")
print("=" * 80)


property_results = evaluate_property_r2(
    model,
    test_loader
)


for name, result in property_results.items():

    print(
        f"{name:45s} "
        f"R2={result['R2']:.4f}"
    )


pd.DataFrame(
    property_results
).T.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "property_r2_results.csv"
    )
)


# ==============================================================================
# 54. LATENT → PROPERTY RIDGE REGRESSION
# ==============================================================================

print()
print("=" * 80)
print("LATENT REPRESENTATION EVALUATION")
print("=" * 80)


ridge_results = []


for i, property_name in enumerate(
    PROPERTY_COLUMNS
):

    ridge = Ridge(
        alpha=1.0
    )

    ridge.fit(
        train_z,
        train_properties[:, i]
    )

    pred = ridge.predict(
        test_z
    )

    r2 = r2_score(
        test_properties[:, i],
        pred
    )

    ridge_results.append({

        "property":
            property_name,

        "ridge_R2":
            r2
    })


    print(
        f"{property_name:45s} "
        f"Ridge R2={r2:.4f}"
    )


ridge_df = pd.DataFrame(
    ridge_results
)


ridge_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "latent_ridge_results.csv"
    ),
    index=False
)


# ==============================================================================
# 55. KNN LATENT → PROPERTY
# ==============================================================================

print()
print(
    "Running KNN latent-property evaluation..."
)


knn_results = []


# Use a subset of training data if necessary
knn_train_limit = min(
    50000,
    len(train_z)
)


rng = np.random.default_rng(
    SEED
)


knn_train_indices = rng.choice(
    len(train_z),
    size=knn_train_limit,
    replace=False
)


knn_train_z = train_z[
    knn_train_indices
]

knn_train_properties = (
    train_properties[
        knn_train_indices
    ]
)


for i, property_name in enumerate(
    PROPERTY_COLUMNS
):

    knn = KNeighborsRegressor(
        n_neighbors=10,
        weights="distance",
        n_jobs=-1
    )

    knn.fit(
        knn_train_z,
        knn_train_properties[:, i]
    )

    pred = knn.predict(
        test_z
    )

    r2 = r2_score(
        test_properties[:, i],
        pred
    )

    knn_results.append({

        "property":
            property_name,

        "knn_R2":
            r2
    })


    print(
        f"{property_name:45s} "
        f"KNN R2={r2:.4f}"
    )


knn_df = pd.DataFrame(
    knn_results
)


knn_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "latent_knn_results.csv"
    ),
    index=False
)


# ==============================================================================
# 56. SPEARMAN PROPERTY / LATENT DISTANCE
# ==============================================================================

print()
print(
    "Calculating latent/property distance correlation..."
)


# Limit pairwise computation for memory
distance_sample_size = min(
    10000,
    len(test_z)
)


distance_indices = rng.choice(
    len(test_z),
    size=distance_sample_size,
    replace=False
)


z_sample = test_z[
    distance_indices
]

p_sample = test_properties[
    distance_indices
]


z_norm = z_sample / np.clip(
    np.linalg.norm(
        z_sample,
        axis=1,
        keepdims=True
    ),
    1e-8,
    None
)


p_norm = p_sample / np.clip(
    np.linalg.norm(
        p_sample,
        axis=1,
        keepdims=True
    ),
    1e-8,
    None
)


z_distance = (
    1.0 -
    z_norm @ z_norm.T
)


p_distance = (
    1.0 -
    p_norm @ p_norm.T
)


upper = np.triu_indices(
    distance_sample_size,
    k=1
)


rho, rho_p = spearmanr(
    z_distance[upper],
    p_distance[upper]
)


print(
    f"Spearman distance correlation: "
    f"{rho:.4f}"
)

print(
    f"Spearman p-value: "
    f"{rho_p:.6e}"
)


# ==============================================================================
# 57. RECONSTRUCTION ACCURACY
# ==============================================================================

@torch.no_grad()
def reconstruction_accuracy(
    model,
    loader
):

    model.eval()

    cat_correct = 0
    cat_total = 0

    an_correct = 0
    an_total = 0

    pbar = tqdm(
        loader,
        desc="Reconstruction evaluation",
        unit="batch"
    )

    for batch in pbar:

        cation = batch[
            "cation"
        ].to(
            DEVICE,
            non_blocking=True
        )

        anion = batch[
            "anion"
        ].to(
            DEVICE,
            non_blocking=True
        )

        chemical = batch[
            "chemical"
        ].to(
            DEVICE,
            non_blocking=True
        )

        charge = batch[
            "charge"
        ].to(
            DEVICE,
            non_blocking=True
        )

        properties = batch[
            "properties"
        ].to(
            DEVICE,
            non_blocking=True
        )

        if AMP_ENABLED:

            with torch.autocast(
                device_type="cuda",
                dtype=AMP_DTYPE
            ):

                outputs = model(
                    cation,
                    anion,
                    chemical,
                    charge,
                    properties,
                    decode=True
                )

        else:

            outputs = model(
                cation,
                anion,
                chemical,
                charge,
                properties,
                decode=True
            )

        cat_pred = (
            outputs[
                "cation_logits"
            ].argmax(
                dim=-1
            )
        )

        an_pred = (
            outputs[
                "anion_logits"
            ].argmax(
                dim=-1
            )
        )

        cat_target = (
            outputs[
                "cation_target"
            ]
        )

        an_target = (
            outputs[
                "anion_target"
            ]
        )

        cat_mask = (
            cat_target != PAD_ID
        )

        an_mask = (
            an_target != PAD_ID
        )

        cat_correct += (
            (
                cat_pred[
                    cat_mask
                ]
                ==
                cat_target[
                    cat_mask
                ]
            )
            .sum()
            .item()
        )

        cat_total += (
            cat_mask
            .sum()
            .item()
        )

        an_correct += (
            (
                an_pred[
                    an_mask
                ]
                ==
                an_target[
                    an_mask
                ]
            )
            .sum()
            .item()
        )

        an_total += (
            an_mask
            .sum()
            .item()
        )

    return {

        "cation_token_accuracy":
            cat_correct /
            max(cat_total, 1),

        "anion_token_accuracy":
            an_correct /
            max(an_total, 1)
    }


reconstruction_results = (
    reconstruction_accuracy(
        model,
        test_loader
    )
)


print()
print(
    f"Cation token accuracy: "
    f"{reconstruction_results['cation_token_accuracy']:.4f}"
)

print(
    f"Anion token accuracy : "
    f"{reconstruction_results['anion_token_accuracy']:.4f}"
)


# ==============================================================================
# 58. SAVE ALL RESULTS
# ==============================================================================

summary = {

    "dataset_rows":
        int(len(df)),

    "train_samples":
        int(len(train_idx)),

    "validation_samples":
        int(len(val_idx)),

    "test_samples":
        int(len(test_idx)),

    "vocab_size":
        int(len(vocab)),

    "chemical_dimension":
        int(
            chemical_features_scaled.shape[1]
        ),

    "charge_dimension":
        int(
            charge_features_scaled.shape[1]
        ),

    "model_dimension":
        int(D_MODEL),

    "latent_dimension":
        int(LATENT_DIM),

    "total_parameters":
        int(total_params),

    "trainable_parameters":
        int(trainable_params),

    "best_validation_loss":
        float(best_val_loss),

    "spearman_distance_correlation":
        float(rho),

    "spearman_p_value":
        float(rho_p),

    "cation_token_accuracy":
        float(
            reconstruction_results[
                "cation_token_accuracy"
            ]
        ),

    "anion_token_accuracy":
        float(
            reconstruction_results[
                "anion_token_accuracy"
            ]
        )
}


with open(
    os.path.join(
        OUTPUT_DIR,
        "training_summary.json"
    ),
    "w"
) as f:

    json.dump(
        summary,
        f,
        indent=4
    )


# ==============================================================================
# 59. SAVE SCALERS
# ==============================================================================

import pickle


with open(
    os.path.join(
        OUTPUT_DIR,
        "chemical_scaler.pkl"
    ),
    "wb"
) as f:

    pickle.dump(
        chemical_scaler,
        f
    )


with open(
    os.path.join(
        OUTPUT_DIR,
        "charge_scaler.pkl"
    ),
    "wb"
) as f:

    pickle.dump(
        charge_scaler,
        f
    )


with open(
    os.path.join(
        OUTPUT_DIR,
        "property_scaler.pkl"
    ),
    "wb"
) as f:

    pickle.dump(
        property_scaler,
        f
    )


# ==============================================================================
# 60. FINAL SUMMARY
# ==============================================================================

print()
print("=" * 80)
print("PAIR-LATENT V3.2 COMPLETED")
print("=" * 80)

print()
print(
    f"Output directory:"
)

print(
    OUTPUT_DIR
)

print()
print(
    "Generated files:"
)

print(
    "  best_model.pt"
)

print(
    "  pair_latent_v3_2_final.pt"
)

print(
    "  training_history.csv"
)

print(
    "  property_r2_results.csv"
)

print(
    "  latent_ridge_results.csv"
)

print(
    "  latent_knn_results.csv"
)

print(
    "  latent_representations.npz"
)

print(
    "  training_summary.json"
)

print(
    "  chemical_scaler.pkl"
)

print(
    "  charge_scaler.pkl"
)

print(
    "  property_scaler.pkl"
)

print()
print(
    "Final latent dimension: "
    f"{LATENT_DIM}D"
)

print(
    "Final molecular fusion representation: 256D"
)

print(
    "Property-aligned representation: 128D"
)

print(
    "VAE input: 384D"
)

print(
    "PAIR-Latent VAE bottleneck: 128D"
)

print()
print("=" * 80)
print("DONE")
print("=" * 80)