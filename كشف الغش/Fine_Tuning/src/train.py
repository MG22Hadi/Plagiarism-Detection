print("Program started")
import os
os.environ["PYTHONFAULTHANDLER"] = "1"

print("Step 1: Importing torch...")
import torch
print(f"Torch imported, CUDA available: {torch.cuda.is_available()}")

print("Step 2: Importing sentence_transformers...")
from sentence_transformers import SentenceTransformer
print("Step 3: Importing Trainer components...")
from sentence_transformers import SentenceTransformerTrainer, SentenceTransformerTrainingArguments, losses
print("Imports finished successfully!")

from model_loader import load_model
from data_loader import load_pan_dataset

print("Imports finished")

# -----------------------
# Load model
# -----------------------

model, device = load_model()

print("Model loaded")
# -----------------------
# Load dataset
# -----------------------

train_dataset, val_dataset, test_dataset = load_pan_dataset()

print("Datasets loaded")

# -----------------------
# Verify datasets
# -----------------------

def verify_dataset(dataset, name):
    print(f"\nChecking {name} dataset...")

    for i, sample in enumerate(dataset):

        if not isinstance(sample["sentence1"], str):
            raise ValueError(
                f"{name}: sentence1 at index {i} is {type(sample['sentence1'])}"
            )

        if not isinstance(sample["sentence2"], str):
            raise ValueError(
                f"{name}: sentence2 at index {i} is {type(sample['sentence2'])}"
            )

        if sample["sentence1"].strip() == "":
            raise ValueError(
                f"{name}: Empty sentence1 at index {i}"
            )

        if sample["sentence2"].strip() == "":
            raise ValueError(
                f"{name}: Empty sentence2 at index {i}"
            )

    print(f"{name} dataset is valid.")


verify_dataset(train_dataset, "Train")
verify_dataset(val_dataset, "Validation")
verify_dataset(test_dataset, "Test")


# -----------------------
# Use full dataset
# -----------------------

train_data = train_dataset
val_data = val_dataset


# -----------------------
# Training arguments
# -----------------------

args = SentenceTransformerTrainingArguments(

    # Where checkpoints will be saved
    output_dir="outputs/full_training",

    # Full training
    num_train_epochs=3,

    # CPU friendly batch size
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,

    # Fine-tuning learning rate
    learning_rate=2e-5,

    # Evaluation
    eval_strategy="steps",
    eval_steps=1000,

    # Save checkpoints
    save_steps=1000,

    # Logging
    logging_steps=100,

    # Disable wandb etc.
    report_to="none"
)


# -----------------------
# Loss function
# -----------------------

loss = losses.CosineSimilarityLoss(
    model=model
)


# -----------------------
# Trainer
# -----------------------

trainer = SentenceTransformerTrainer(

    model=model,

    args=args,

    train_dataset=train_data,

    eval_dataset=val_data,

    loss=loss
)


# -----------------------
# Start training
# -----------------------

for name, dataset in [
    ("Train", train_dataset),
    ("Validation", val_dataset),
    ("Test", test_dataset),
]:
    for i, sample in enumerate(dataset):
        if not isinstance(sample["sentence1"], str) or not isinstance(sample["sentence2"], str):
            raise ValueError(f"{name}: invalid sample at index {i}")
        
trainer.train()


# -----------------------
# Save final model
# -----------------------

model.save(
    "models/pan_minilm_final"
)


print("Full training finished successfully!")