import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class GpuTrainer:
    """GPU-accelerated trainer for knowledge tiles using Hugging Face transformers."""

    def __init__(self, model_name="distilgpt2", device="cuda", lr=5e-5):
        self.model_name = model_name
        self.device = device
        self.lr = lr
        self.model = None
        self.tokenizer = None
        self.optimizer = None
        self.loss_history = []
        self.step_times = []
        self.vram_mb = 0.0

    def load_model(self):
        """Load model and tokenizer onto the target device.

        CRITICAL: tokenizer.pad_token is set to eos_token *before* any
        padding operation to avoid the cu126 padding bug.
        """
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        # CRITICAL: must set pad_token before any padding occurs
        self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(self.model_name)
        self.model.to(self.device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr)

        if self.device == "cuda" and torch.cuda.is_available():
            self.vram_mb = torch.cuda.memory_allocated(self.device) / (1024 ** 2)

    def frame_tiles(self, tiles: list[str]) -> list[str]:
        """Create training texts from knowledge tiles using 3 pedagogical prefixes.

        Each tile yields three framed strings suitable for causal LM training.
        """
        prefixes = [
            "Explain the following knowledge tile in detail:\n",
            "Summarize the key points of this knowledge tile:\n",
            "Describe a practical application of this knowledge tile:\n",
        ]
        pairs = []
        for tile in tiles:
            for prefix in prefixes:
                pairs.append(f"{prefix}{tile}")
        return pairs

    def train_step(self, pairs, batch_size=4) -> float:
        """Run a single training step and return the loss scalar.

        Uses direct tensor ops—no Dataset or DataLoader—to avoid the
        cu126 padding bug.  The model is called with input_ids,
        attention_mask, and labels=input_ids.
        """
        self.model.train()

        encodings = self.tokenizer(
            pairs[:batch_size],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        )

        input_ids = encodings["input_ids"].to(self.device)
        attention_mask = encodings["attention_mask"].to(self.device)

        start = time.time()
        self.optimizer.zero_grad()
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=input_ids,
        )
        loss = outputs.loss
        loss.backward()
        self.optimizer.step()
        elapsed = time.time() - start

        self.loss_history.append(loss.item())
        self.step_times.append(elapsed)
        return loss.item()

    def generate(self, prompt, max_new_tokens=50, temperature=0.7) -> str:
        """Generate text from a prompt."""
        self.model.eval()
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)

    def stats(self) -> dict:
        """Return training statistics."""
        steps_per_sec = 0.0
        if self.step_times:
            avg_time = sum(self.step_times) / len(self.step_times)
            if avg_time > 0:
                steps_per_sec = 1.0 / avg_time

        return {
            "loss_history": self.loss_history,
            "steps_per_sec": steps_per_sec,
            "vram_mb": self.vram_mb,
        }
