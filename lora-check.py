import json
from safetensors.torch import load_file

weights = load_file("eurollm9b-buddy-lora/adapter_model.safetensors")
trainable_params = sum(t.numel() for t in weights.values())
total_params = 9_150_000_000  # EuroLLM-9B-Instruct approx. total

with open("eurollm9b-buddy-lora/adapter_config.json", "r", encoding="utf-8") as f:
    cfg = json.load(f)

print(f"Trainable params: {trainable_params:,} ({100 * trainable_params / total_params:.2f}%)")
print(f"LoRA Rank (r): {cfg.get('r')} | Alpha: {cfg.get('lora_alpha')}")
print(f"Target modules: {cfg.get('target_modules')}")