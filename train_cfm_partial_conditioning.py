
# ================================================================
# PARTIAL-CONDITIONED FLOW MATCHING FOR IONIC-LIQUID GENERATION
# ================================================================

import os
import json
import time
import random
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import TensorDataset, DataLoader


# ================================================================
# 1. CONFIGURATION
# ================================================================

SEED = 42

BASE_DIR = "/home/rana/Pair_Latent_Phase"

DATA_PATH = os.path.join(
    BASE_DIR,
    "cfm_data",
    "cfm_training_data.npz"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "cfm_partial_conditioning_output"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

LATENT_DIM = 128
CONDITION_DIM = 14
MASK_DIM = 14

TIME_EMBED_DIM = 32

HIDDEN_DIM = 512
NUM_RES_BLOCKS = 4
DROPOUT = 0.10

BATCH_SIZE = 1024
EVAL_BATCH_SIZE = 2048

EPOCHS = 150
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 1e-5

GRAD_CLIP = 1.0
EARLY_STOPPING_PATIENCE = 20

NUM_WORKERS = 4

USE_AMP = DEVICE.type == "cuda"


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
# 2. REPRODUCIBILITY
# ================================================================

def set_seed(seed=42):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = True


set_seed(SEED)


print("=" * 75)
print("PARTIAL-CONDITIONED CONDITIONAL FLOW MATCHING")
print("=" * 75)

print("Device:", DEVICE)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


# ================================================================
# 3. LOAD DATA
# ================================================================

print("\nLoading CFM dataset...")

data = np.load(DATA_PATH)

train_latents = data["train_latents"].astype(np.float32)
val_latents = data["val_latents"].astype(np.float32)
test_latents = data["test_latents"].astype(np.float32)

train_conditions = data["train_conditions"].astype(np.float32)
val_conditions = data["val_conditions"].astype(np.float32)
test_conditions = data["test_conditions"].astype(np.float32)


# ================================================================
# 4. DATA VALIDATION
# ================================================================

def validate_split(name, latents, conditions):

    print(f"\n{name}")

    print("Latents:", latents.shape)
    print("Conditions:", conditions.shape)

    assert latents.ndim == 2
    assert conditions.ndim == 2

    assert latents.shape[1] == LATENT_DIM
    assert conditions.shape[1] == CONDITION_DIM

    assert latents.shape[0] == conditions.shape[0]

    assert np.isfinite(latents).all()
    assert np.isfinite(conditions).all()

    print("Latent mean:", float(latents.mean()))
    print("Latent std:", float(latents.std()))

    print("Condition mean:", float(conditions.mean()))
    print("Condition std:", float(conditions.std()))

    print("Validation passed.")


validate_split(
    "TRAIN",
    train_latents,
    train_conditions
)

validate_split(
    "VALIDATION",
    val_latents,
    val_conditions
)

validate_split(
    "TEST",
    test_latents,
    test_conditions
)


assert len(PROPERTY_ORDER) == CONDITION_DIM


for split in ["train", "val", "test"]:

    if f"{split}_indices" in data.files:

        print(
            f"{split} indices:",
            data[f"{split}_indices"].shape
        )


# ================================================================
# 5. RANDOM PROPERTY MASK GENERATION
# ================================================================

def generate_random_masks(
    num_samples,
    condition_dim=14,
    seed=None
):
    """
    Generate masks with a uniformly sampled number of
    selected properties between 1 and 14.

    Mask value:
        1 = property selected
        0 = property unspecified

    Each sample gets its own randomly selected subset.
    """

    generator = torch.Generator(device="cpu")

    if seed is not None:
        generator.manual_seed(seed)

    # Random number of selected properties per sample.
    number_selected = torch.randint(
        low=1,
        high=condition_dim + 1,
        size=(num_samples, 1),
        generator=generator
    )

    # Random property ranking for each sample.
    random_scores = torch.rand(
        num_samples,
        condition_dim,
        generator=generator
    )

    # Select the required number of properties.
    masks = (
        random_scores.argsort(dim=1)
        < number_selected
    ).float()

    return masks


# Generate fixed validation and test masks.
# These remain unchanged throughout training.

val_masks = generate_random_masks(
    len(val_latents),
    CONDITION_DIM,
    seed=SEED + 1000
)

test_masks = generate_random_masks(
    len(test_latents),
    CONDITION_DIM,
    seed=SEED + 2000
)


# ================================================================
# 6. MASK DISTRIBUTION CHECK
# ================================================================

def report_mask_distribution(name, masks):

    selected_counts = masks.sum(dim=1).numpy()

    print("\n" + name)
    print("-" * 50)

    for count in range(1, CONDITION_DIM + 1):

        percentage = (
            np.mean(selected_counts == count) * 100
        )

        print(
            f"{count:2d} selected properties: "
            f"{percentage:.2f}%"
        )

    print(
        "Average selected properties:",
        float(selected_counts.mean())
    )


report_mask_distribution(
    "VALIDATION MASK DISTRIBUTION",
    val_masks
)

report_mask_distribution(
    "TEST MASK DISTRIBUTION",
    test_masks
)


# ================================================================
# 7. PYTORCH DATASETS AND DATALOADERS
# ================================================================

# Training masks are generated dynamically during training.

train_dataset = TensorDataset(
    torch.from_numpy(train_latents),
    torch.from_numpy(train_conditions)
)


# Validation and test masks are fixed.

val_dataset = TensorDataset(
    torch.from_numpy(val_latents),
    torch.from_numpy(val_conditions),
    val_masks
)

test_dataset = TensorDataset(
    torch.from_numpy(test_latents),
    torch.from_numpy(test_conditions),
    test_masks
)


train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=USE_AMP,
    drop_last=False,
    persistent_workers=NUM_WORKERS > 0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=EVAL_BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=USE_AMP,
    persistent_workers=NUM_WORKERS > 0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=EVAL_BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=USE_AMP,
    persistent_workers=NUM_WORKERS > 0
)


# ================================================================
# 8. TIME EMBEDDING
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

        embedding = torch.cat(
            [
                torch.sin(angles),
                torch.cos(angles)
            ],
            dim=1
        )

        return embedding


# ================================================================
# 9. RESIDUAL BLOCK
# ================================================================

class ResidualBlock(nn.Module):

    def __init__(
        self,
        hidden_dim,
        dropout=0.1
    ):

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


# ================================================================
# 10. PARTIAL-CONDITIONED CFM NETWORK
# ================================================================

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

        self.time_embedding = (
            SinusoidalTimeEmbedding(
                time_embed_dim
            )
        )

        # 128 latent dimensions
        # 14 property values
        # 14 property masks
        # 32 time embedding dimensions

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

        # Prevent unspecified property values from
        # contributing to the conditioning input.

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

        hidden = self.input_layer(
            combined
        )

        hidden = self.residual_blocks(
            hidden
        )

        velocity = self.output_layer(
            hidden
        )

        return velocity


# ================================================================
# 11. INITIALIZE MODEL
# ================================================================

model = ConditionalFlowMatching(

    latent_dim=LATENT_DIM,

    condition_dim=CONDITION_DIM,

    mask_dim=MASK_DIM,

    time_embed_dim=TIME_EMBED_DIM,

    hidden_dim=HIDDEN_DIM,

    num_res_blocks=NUM_RES_BLOCKS,

    dropout=DROPOUT

).to(DEVICE)


total_parameters = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)


print("\n" + "=" * 75)
print("MODEL CONFIGURATION")
print("=" * 75)

print(model)

print("\nTrainable parameters:", f"{total_parameters:,}")

print("Latent dimension:", LATENT_DIM)
print("Property dimension:", CONDITION_DIM)
print("Mask dimension:", MASK_DIM)
print("Total conditioning dimension:", CONDITION_DIM + MASK_DIM)


# ================================================================
# 12. OPTIMIZER AND SCHEDULER
# ================================================================

optimizer = torch.optim.AdamW(

    model.parameters(),

    lr=LEARNING_RATE,

    weight_decay=WEIGHT_DECAY
)


scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(

    optimizer,

    mode="min",

    factor=0.5,

    patience=5
)


scaler = torch.cuda.amp.GradScaler(
    enabled=USE_AMP
)


# ================================================================
# 13. CONDITIONAL FLOW MATCHING LOSS
# ================================================================

def flow_matching_loss(

    model,

    x1,

    conditions,

    condition_mask

):

    batch_size = x1.size(0)

    # Source distribution: standard Gaussian.

    x0 = torch.randn_like(x1)

    # Random interpolation time.

    t = torch.rand(
        batch_size,
        device=x1.device
    )

    t_column = t.unsqueeze(1)

    # Linear interpolation.

    x_t = (
        (1.0 - t_column) * x0
        +
        t_column * x1
    )

    # Target velocity.

    target_velocity = (
        x1 - x0
    )

    # Predicted velocity.

    predicted_velocity = model(
        x_t,
        t,
        conditions,
        condition_mask
    )

    loss = F.mse_loss(
        predicted_velocity.float(),
        target_velocity.float()
    )

    return loss


# ================================================================
# 14. FIXED VALIDATION NOISE AND TIME
# ================================================================

validation_generator = torch.Generator(
    device="cpu"
)

validation_generator.manual_seed(
    SEED + 3000
)

val_x0 = torch.randn(
    len(val_dataset),
    LATENT_DIM,
    generator=validation_generator
).to(DEVICE)

val_t = torch.rand(
    len(val_dataset),
    generator=validation_generator
).to(DEVICE)


# ================================================================
# 15. VALIDATION FUNCTION
# ================================================================

@torch.no_grad()
def evaluate_model(

    model,

    loader,

    fixed_noise=None,

    fixed_time=None

):

    model.eval()

    total_loss = 0.0
    total_samples = 0

    start_index = 0

    for x1, conditions, condition_mask in loader:

        x1 = x1.to(
            DEVICE,
            non_blocking=True
        )

        conditions = conditions.to(
            DEVICE,
            non_blocking=True
        )

        condition_mask = condition_mask.to(
            DEVICE,
            non_blocking=True
        )

        batch_size = x1.size(0)

        if fixed_noise is None:

            x0 = torch.randn_like(x1)

            t = torch.rand(
                batch_size,
                device=DEVICE
            )

        else:

            end_index = (
                start_index + batch_size
            )

            x0 = fixed_noise[
                start_index:end_index
            ]

            t = fixed_time[
                start_index:end_index
            ]

            start_index = end_index

        t_column = t.unsqueeze(1)

        x_t = (
            (1.0 - t_column) * x0
            +
            t_column * x1
        )

        target_velocity = (
            x1 - x0
        )

        with torch.cuda.amp.autocast(
            enabled=USE_AMP
        ):

            predicted_velocity = model(
                x_t,
                t,
                conditions,
                condition_mask
            )

            loss = F.mse_loss(
                predicted_velocity.float(),
                target_velocity.float()
            )

        total_loss += (
            loss.item() * batch_size
        )

        total_samples += batch_size

    return total_loss / total_samples


# ================================================================
# 16. TRAINING FUNCTION
# ================================================================

def train_one_epoch(model, loader):

    model.train()

    total_loss = 0.0
    total_samples = 0

    for batch_idx, (x1, conditions) in enumerate(loader):

        x1 = x1.to(
            DEVICE,
            non_blocking=True
        )

        conditions = conditions.to(
            DEVICE,
            non_blocking=True
        )

        # Generate a new random subset of properties
        # for every sample in every training batch.

        condition_mask = generate_random_masks(
            num_samples=x1.size(0),
            condition_dim=CONDITION_DIM
        ).to(DEVICE)

        optimizer.zero_grad(
            set_to_none=True
        )

        with torch.cuda.amp.autocast(
            enabled=USE_AMP
        ):

            loss = flow_matching_loss(
                model,
                x1,
                conditions,
                condition_mask
            )

        scaler.scale(loss).backward()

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

        batch_size = x1.size(0)

        total_loss += (
            loss.item() * batch_size
        )

        total_samples += batch_size

    return total_loss / total_samples


# ================================================================
# 17. TRAINING LOOP
# ================================================================

best_val_loss = float("inf")

epochs_without_improvement = 0

history = []

# Use a new filename to preserve the old full-condition CFM.

best_checkpoint_path = os.path.join(
    OUTPUT_DIR,
    "best_cfm_partial_conditioned_model.pt"
)


print("\n" + "=" * 75)
print("STARTING PARTIAL-CONDITIONED CFM TRAINING")
print("=" * 75)

training_start = time.time()


for epoch in range(1, EPOCHS + 1):

    epoch_start = time.time()

    train_loss = train_one_epoch(
        model,
        train_loader
    )

    val_loss = evaluate_model(
        model,
        val_loader,
        fixed_noise=val_x0,
        fixed_time=val_t
    )

    scheduler.step(
        val_loss
    )

    current_lr = optimizer.param_groups[0]["lr"]

    epoch_time = (
        time.time() - epoch_start
    )

    history.append({

        "epoch": epoch,

        "train_loss": train_loss,

        "validation_loss": val_loss,

        "learning_rate": current_lr,

        "epoch_time_seconds": epoch_time

    })

    print(

        f"Epoch [{epoch:03d}/{EPOCHS}] "

        f"Train Loss: {train_loss:.6f} "

        f"Val Loss: {val_loss:.6f} "

        f"LR: {current_lr:.2e} "

        f"Time: {epoch_time:.1f}s"

    )

    # ------------------------------------------------------------
    # SAVE BEST MODEL
    # ------------------------------------------------------------

    if val_loss < best_val_loss:

        best_val_loss = val_loss

        epochs_without_improvement = 0

        checkpoint = {

            "epoch": epoch,

            "model_state_dict": model.state_dict(),

            "optimizer_state_dict": optimizer.state_dict(),

            "best_val_loss": best_val_loss,

            "model_config": {

                "latent_dim": LATENT_DIM,

                "condition_dim": CONDITION_DIM,

                "mask_dim": MASK_DIM,

                "time_embed_dim": TIME_EMBED_DIM,

                "hidden_dim": HIDDEN_DIM,

                "num_res_blocks": NUM_RES_BLOCKS,

                "dropout": DROPOUT

            },

            "property_order": PROPERTY_ORDER,

            "conditioning_type": "Partial property conditioning",

            "masking_strategy": (
                "Uniform random selection of 1 to 14 properties per sample"
            ),

            "masked_condition_value": 0.0,

            "latent_source": "PAIR-Latent deterministic mu",

            "flow_matching_type": "Conditional Flow Matching"

        }

        torch.save(
            checkpoint,
            best_checkpoint_path
        )

        print("  Best partial-conditioned CFM model saved.")

    else:

        epochs_without_improvement += 1

    # Save training history after every epoch.

    pd.DataFrame(history).to_csv(

        os.path.join(
            OUTPUT_DIR,
            "cfm_partial_training_history.csv"
        ),

        index=False

    )

    # ------------------------------------------------------------
    # EARLY STOPPING
    # ------------------------------------------------------------

    if (
        epochs_without_improvement
        >= EARLY_STOPPING_PATIENCE
    ):

        print("\nEarly stopping triggered.")

        break


# ================================================================
# 18. LOAD BEST MODEL
# ================================================================

print("\n" + "=" * 75)
print("LOADING BEST PARTIAL-CONDITIONED CFM MODEL")
print("=" * 75)

checkpoint = torch.load(

    best_checkpoint_path,

    map_location=DEVICE,

    weights_only=False

)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

print("Best epoch:", checkpoint["epoch"])

print(
    "Best validation loss:",
    checkpoint["best_val_loss"]
)


# ================================================================
# 19. FINAL TEST EVALUATION
# ================================================================

test_generator = torch.Generator(
    device="cpu"
)

test_generator.manual_seed(
    SEED + 4000
)

test_x0 = torch.randn(
    len(test_dataset),
    LATENT_DIM,
    generator=test_generator
).to(DEVICE)

test_t = torch.rand(
    len(test_dataset),
    generator=test_generator
).to(DEVICE)


test_loss = evaluate_model(

    model,

    test_loader,

    fixed_noise=test_x0,

    fixed_time=test_t

)


print("\n" + "=" * 75)
print("FINAL TEST RESULTS")
print("=" * 75)

print("Best epoch:", checkpoint["epoch"])

print(
    "Best validation loss:",
    checkpoint["best_val_loss"]
)

print(
    "Test loss:",
    test_loss
)


# ================================================================
# 20. SAVE FINAL RESULTS
# ================================================================

training_time = (
    time.time() - training_start
)

results = {

    "best_epoch": int(checkpoint["epoch"]),

    "best_validation_loss": float(
        checkpoint["best_val_loss"]
    ),

    "test_loss": float(test_loss),

    "total_parameters": int(
        total_parameters
    ),

    "training_time_seconds": float(
        training_time
    ),

    "latent_dimension": LATENT_DIM,

    "property_dimension": CONDITION_DIM,

    "mask_dimension": MASK_DIM,

    "total_conditioning_dimension": (
        CONDITION_DIM + MASK_DIM
    ),

    "batch_size": BATCH_SIZE,

    "learning_rate": LEARNING_RATE,

    "hidden_dimension": HIDDEN_DIM,

    "residual_blocks": NUM_RES_BLOCKS,

    "property_order": PROPERTY_ORDER,

    "conditioning_type": "Partial property conditioning",

    "masking_strategy": (
        "Uniform random selection of 1 to 14 properties per sample"
    )

}


with open(

    os.path.join(
        OUTPUT_DIR,
        "cfm_partial_conditioning_results.json"
    ),

    "w"

) as f:

    json.dump(
        results,
        f,
        indent=4
    )


print("\n" + "=" * 75)
print("PARTIAL-CONDITIONED CFM TRAINING COMPLETED")
print("=" * 75)

print(
    "Training time:",
    round(training_time / 60, 2),
    "minutes"
)

print("\nGenerated files:")

print(best_checkpoint_path)

print(
    os.path.join(
        OUTPUT_DIR,
        "cfm_partial_training_history.csv"
    )
)

print(
    os.path.join(
        OUTPUT_DIR,
        "cfm_partial_conditioning_results.json"
    )
)

print("\nAll operations completed successfully.")
