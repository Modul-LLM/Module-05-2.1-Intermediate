from datasets import load_dataset
from transformers import AutoTokenizer

MODEL = "Qwen/Qwen3-0.6B"   # bebas pilih saja yang mau dipakai chat templatenya

# Load Alpaca. Kalau tidak ingin download,
# ganti saja langsung sampled_from_train
# dengan list dictionary yang berisi
# key input, output, dan instruction
dataset = load_dataset("tatsu-lab/alpaca")

# ambil beberapa data random
sampled_from_train = dataset["train"].shuffle().select(range(10))

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL, use_fast=True)

# Format and tokenize using chat template
def format_with_chat_template(example):
    messages = [
        {"role": "system", "content": example["instruction"]},
        {"role": "user", "content": example["input"]},
        {"role": "assistant", "content": example["output"]},
    ]
    conversation = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )
    return conversation

for sample in sampled_from_train:
  # untuk melihat bentuk teksnya yang sudah 
  # dibentuk menggunakan template
  formatted_message = format_with_chat_template(sample)
  print(formatted_message)
  print("==="*30)


