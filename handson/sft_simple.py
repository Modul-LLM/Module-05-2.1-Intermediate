from trl import SFTTrainer, SFTConfig
from datasets import load_dataset

dataset = load_dataset("alpaca", "train")

def preprocess_function(example):
    # beberapa data di dataset alpaca hanya memiliki instruction, tidak ada input
    # handlingnya beragam, di sini sederhana saja. Kalau tidak ada input,
    # instruction dianggap jadi input user langsung saja
    if example["input"]:
        return {
            "messages": [
                {"role": "system", "content": example["instruction"]},
                {"role": "user", "content": example["input"]},
                {"role": "assistant", "content": example["output"]},
            ]
        }
    return {
        "messages": [
            {"role": "user", "content": example["instruction"]},
            {"role": "assistant", "content": example["output"]},
        ]
    }

dataset = dataset.map(preprocess_function, remove_columns=["instruction", "input", "output"])

trainer = SFTTrainer(
    model="Qwen/Qwen3-0.6B-Base",
    args=SFTConfig(
        output_dir="Qwen3-0.6B-Instruct",
        chat_template_path="HuggingFaceTB/SmolLM3-3B",
    ),
    train_dataset=dataset,
)
trainer.train()