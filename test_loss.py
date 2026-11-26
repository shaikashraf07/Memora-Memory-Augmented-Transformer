
import torch
from src.training.metrics import LanguageModelMetrics

# Batch of 2 sequences, 4 tokens each, vocabulary size 10
torch.manual_seed(42)

logits = torch.randn(2, 4, 10)
labels = torch.tensor([
    [1, 2, 3, 4],
    [5, 6, 7, -100]
])

# Run Memora's existing loss implementation
actual_loss = LanguageModelMetrics.compute_loss(
    logits,
    labels,
    ignore_index=-100,
    label_smoothing=0.0
)

# Independently calculate next-token cross-entropy
expected_loss = torch.nn.functional.cross_entropy(
    logits[:, :-1, :].contiguous().reshape(-1, 10),
    labels[:, 1:].contiguous().reshape(-1),
    ignore_index=-100
)

print("Memora loss:", actual_loss.item())
print("Expected loss:", expected_loss.item())

assert torch.allclose(
    actual_loss, expected_loss, atol=1e-6
), "Next-token loss calculation is incorrect"

print("PASS: Next-token loss alignment verified")
