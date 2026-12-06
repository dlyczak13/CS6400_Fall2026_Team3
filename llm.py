"""Instruction-tuned chat LLM shared by query rewriting and answer generation.

One model serves both steps, so differences between pipeline configurations
come from the retrieval components, not from swapping models. Decoding is
greedy, so runs are reproducible.
"""
from __future__ import annotations


# Open weights (no Hugging Face login needed) and small enough for a Colab T4 or a laptop.
# Any chat model works, e.g. meta-llama/Llama-3.1-8B-Instruct (gated, ~16 GB in fp16).
DEFAULT_MODEL = "Qwen/Qwen2.5-3B-Instruct"


def default_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class ChatModel:
    """A Hugging Face chat model on CUDA, Apple MPS or CPU."""

    def __init__(self, model_name: str = DEFAULT_MODEL, device: str | None = None) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_name = model_name
        self.device = device or default_device()
        dtype = torch.float32 if self.device == "cpu" else torch.float16
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(self.device)
        self.model.eval()

    def complete(self, messages: list[dict[str, str]], max_new_tokens: int = 128) -> str:
        """The model's reply to a chat conversation, with greedy decoding."""
        import torch

        inputs = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        ).to(self.device)
        with torch.no_grad():
            output = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
            )
        return self.tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
