from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    DataCollatorWithFlattening,
    Trainer,
    TrainingArguments,
)
import torch

MODEL_NAME = "Qwen/Qwen3-0.6B"

# load dataset. Datasetnya tidak punya val split, jadi kita split sendiri dari trainnya
# ini cuma contoh, idealnya perlu dishuffle dulu
train_dataset = load_dataset("id_newspapers_2018", split="train[:20000]")
val_dataset = load_dataset("id_newspapers_2018", split="train[20000:25000]")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.model_max_length = 512  


def tokenize(batch):
    return tokenizer(
        batch["content"],
        truncation=True,
        max_length=512,
        padding="max_length",
    )

# data sudah berbentuk token. Idealnya ini dilakukan terpisah
# anda sudah ditunjukkan cara membuat dataloader terpisah
# silahkan disambungkan sendiri

train_tokenized = train_dataset.map(
    tokenize,
    batched=True,
    remove_columns=["content"],
)

val_tokenized = val_dataset.map(
    tokenize,
    batched=True,
    remove_columns=["content"],
)

collator = DataCollatorWithFlattening()

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    attn_implementation="eager",
    torch_dtype="bfloat16",
)

# ganti ukuran context window
# tujuannya agar hemat VRAM
model.config.max_position_embeddings = 512
model.config.max_length = 512

# metrik sederhana saja, loss dan ppl
# idealnya ini dilakukan terpisah
# agar tidak mengganggu proses training
# anda juga perlu menggunakan benchmark lain
# yang lebih mencerminkan berbagai dimensi
# kemampuan model
def compute_metrics(eval_pred):
    loss = eval_pred.loss
    try:
        ppl = torch.exp(loss)
    except OverflowError:
        ppl = float("inf")
    return {"eval_loss": loss, "perplexity": ppl}


# batch size dan eval batch size perlu disesuaikan
# digunakan nilai yang rendah karena keterbatasan
# resource
args = TrainingArguments(
    output_dir="./qwen3-0.6b-pretrained",
    per_device_train_batch_size=2,
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=8,
    learning_rate=2e-4,
    bf16=True,
    num_train_epochs=1,
    # agar anda bisa cepat melihat saja
    # idealnya step sebelum perlu eval
    # dan menyimpan checkpoint lebih lama
    logging_steps=10,
    save_steps=20,
    eval_steps=20,
    # untuk monitoring, misal anda punya akses ke layanan seperti wandb atau tensorboard terpisah,
    # bisa diganti jadi `tensorboard` atau `wandb`. Selengkapnya bisa langsung cek dokumentasi
    # TrainingArguments untuk melihat metode lain
    report_to="none"
)

# training
trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train_tokenized,
    eval_dataset=val_tokenized,
    data_collator=collator,
    compute_metrics=compute_metrics
)

trainer.train()