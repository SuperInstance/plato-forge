# Plato Forge

GPU-accelerated micro-training on structured knowledge tiles.

Plato Forge wraps Hugging Face `transformers` with a minimal, direct-tensor API that sidesteps the cu126 padding bug by avoiding `DataCollatorForLanguageModeling` and manual `Dataset`/`DataLoader` classes. Instead, tokenization and batching are performed inline with `pad_token = eos_token` set **before** any padding occurs.

## Installation

```bash
pip install -e .
```

Requires PyTorch with CUDA support.

## Quick Start

```python
from plato_forge import GpuTrainer

# Initialize trainer
trainer = GpuTrainer(model_name="distilgpt2", device="cuda", lr=5e-5)
trainer.load_model()

# Define fleet knowledge tiles
fleet_tiles = [
    "The fleet autopilot uses a PID controller with adaptive gain scheduling.",
    "Battery thermal runaway is mitigated via phased coolant injection.",
    "Route optimization employs A* with real-time traffic heuristics.",
]

# Frame tiles into training texts
pairs = trainer.frame_tiles(fleet_tiles)
print(pairs[0])
# Explain the following knowledge tile in detail:
# The fleet autopilot uses a PID controller with adaptive gain scheduling.

# Train for a few steps
for step in range(10):
    loss = trainer.train_step(pairs, batch_size=4)
    print(f"Step {step} loss: {loss:.4f}")

# Generate from a prompt
output = trainer.generate(
    "Explain the following knowledge tile in detail:\n"
    "Battery thermal runaway is mitigated via phased coolant injection.",
    max_new_tokens=50,
    temperature=0.7,
)
print(output)

# Inspect stats
print(trainer.stats())
```

## API

### `GpuTrainer(model_name="distilgpt2", device="cuda", lr=5e-5)`

Create a new trainer instance.

### `load_model()`

Load the tokenizer and model onto the configured device. Sets `tokenizer.pad_token = tokenizer.eos_token` immediately to prevent cu126 padding errors.

### `frame_tiles(tiles: list[str]) -> list[str]`

Expand a list of knowledge tiles into training texts using three pedagogical prefixes:

1. `Explain the following knowledge tile in detail:`
2. `Summarize the key points of this knowledge tile:`
3. `Describe a practical application of this knowledge tile:`

### `train_step(pairs, batch_size=4) -> float`

Run a single optimizer step on the first `batch_size` strings from `pairs`. Returns the scalar loss. Internally uses `model(input_ids=..., attention_mask=..., labels=input_ids)`.

### `generate(prompt, max_new_tokens=50, temperature=0.7) -> str`

Auto-regressive text generation with sampling.

### `stats() -> dict`

Returns a dictionary with:

- `loss_history`: list of loss values per step
- `steps_per_sec`: average steps per second
- `vram_mb`: GPU memory allocated after model load (MB)

## Design Notes

- **No DataCollator**: Direct tensor construction avoids padding bugs in `transformers` cu126 builds.
- **No Dataset/DataLoader**: Keeps the codebase small and the data path fully transparent.
- **pad_token = eos_token**: Set immediately after tokenizer instantiation, before any padding call.
