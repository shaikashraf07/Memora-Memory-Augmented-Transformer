
import torch
from transformers import AutoTokenizer

from src.data.dataloader import (
    WikiTextDataset,
    CollatorForLanguageModeling,
)

tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

tokenizer.add_special_tokens({
    "bos_token": "[BOS]",
    "eos_token": "[EOS]",
})

dataset = WikiTextDataset(
    data_dir="data/wikitext2",
    split="train",
    tokenizer=tokenizer,
    seq_length=64,
    version="2",
)

print("Dataset samples:", len(dataset))

assert len(dataset) > 0, "Dataset is empty"

sample = dataset[0]

print("Sample shape:", sample["input_ids"].shape)

collator = CollatorForLanguageModeling(tokenizer)
batch = collator([dataset[0], dataset[1]])

print("Input shape:", batch["input_ids"].shape)
print("Labels shape:", batch["labels"].shape)

assert batch["input_ids"].shape == batch["labels"].shape

inputs = batch["input_ids"][:, :-1]
targets = batch["labels"][:, 1:]

valid = targets != -100

assert valid.any(), "No valid prediction targets"
assert inputs.shape == targets.shape
# Verify that labels are aligned for next-token prediction
assert torch.equal(
    batch["input_ids"][:, 1:][valid],
    targets[valid]
)

print("Next-token alignment check passed")
print("Next-token alignment check passed")
print("WikiText-2 loader is ready")
