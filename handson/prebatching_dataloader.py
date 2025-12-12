from datasets import load_dataset
from transformers import AutoTokenizer
import torch
from torch.utils.data import Dataset, DataLoader

# ===============================================
# Bagian script yang ini jalannya offline
# sebelum training
# ===============================================
# pake dataset random aja, ambil dikit buat demonstrasi
dataset = load_dataset("id_newspapers_2018", split="train[:1000]")
# bisa juga pake tokenizer yang sudah dilatih
# tinggal ganti parameternya ke path tokenizernya
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-Instruct-2507")

# Qwen3 menggunakan tokenizer qwen2, yang
# tidak ada pad_token. Mereka menyarankan
# diganti EOS aja
tokenizer.pad_token = tokenizer.eos_token
EOS = tokenizer.eos_token


# tokenization, menambahkan EOS,
# menandai start dokumen
# (untuk bikin attention mask nanti)
def tokenize(batch):
    texts = [t + EOS for t in batch["content"]]

    out = tokenizer(texts, add_special_tokens=False)
    
    # buat bikin mask dokumen
    doc_starts = []
    for ids in out["input_ids"]:
        # setiap awal dokumen, nilainya 1
        mask = [1] + [0] * (len(ids) - 1)
        doc_starts.append(mask)

    out["doc_start_mask"] = doc_starts
    return out


tokenized = dataset.map(
    tokenize,
    batched=True,
    remove_columns=dataset.column_names
)


# pake pendekatan paling sederhana buat packing
# semuanya habis tokenize diratain (flatten)
# terus langsung dipotong-potong
# mengikuti batch size
all_ids = []
all_doc_starts = []

for ids, starts in zip(tokenized["input_ids"], tokenized["doc_start_mask"]):
    all_ids.extend(ids)
    all_doc_starts.extend(starts)

all_ids = torch.tensor(all_ids, dtype=torch.long)
all_doc_starts = torch.tensor(all_doc_starts, dtype=torch.long)


# ini sequence length / panjang input yang mau dipake
# sesuaikan aja
SEQ_LEN = 2048

num_chunks = len(all_ids) // SEQ_LEN

# disini, gak diproses sequence terakhir
# yang panjangnya mungkin kurang dari SEQ_LEN
all_ids = all_ids[: num_chunks * SEQ_LEN]
all_doc_starts = all_doc_starts[: num_chunks * SEQ_LEN]

# reshape sebelum disimpan
packed_ids = all_ids.view(num_chunks, SEQ_LEN)
packed_doc_starts = all_doc_starts.view(num_chunks, SEQ_LEN)

# buat ngebatasin attention
# tapi karena gak make padding, jadi 1 semua
# ditulis aja dulu tapi
packed_attention = torch.ones_like(packed_ids, dtype=torch.long)

# simpan
# idealnya menggunakan format lain
# silahkan dieksplorasi sendiri :)
torch.save({
    "input_ids": packed_ids,
    "attention_mask": packed_attention,
    "doc_start_mask": packed_doc_starts
}, "data.pt")

print("Packed:", packed_ids.shape)


# ===============================================
# Di bawah ini idealnya di script terpisah, disimpan
# di sini buat demonstrasi aja
# ===============================================

# implementasi dataset sederhana
class PackedDataset(Dataset):
    def __init__(self, save_path="data.pt"):
        data = torch.load(save_path)
        self.ids = data["input_ids"]
        self.att = data["attention_mask"]
        self.doc = data["doc_start_mask"]

    def __len__(self):
        return self.ids.size(0)

    def __getitem__(self, idx):
        return {
            "input_ids": self.ids[idx],
            "attention_mask": self.att[idx],
            "doc_start_mask": self.doc[idx],
            "labels": self.ids[idx].clone(),
        }


dataset_packed = PackedDataset("data.pt")
# di sini bisa atur batch size dan setting lainnya
# terutama kalau perlu paralel
# tapi kalau mau bisa load paralel,
# ketika menyimpan data, dipecah, jangan 1 file saja
# batch disesuaikan saja, ini cuma contoh
loader = DataLoader(dataset_packed, batch_size=2, shuffle=True)


# ---------------------------------------------
# Check batch
# ---------------------------------------------
batch = next(iter(loader))

print("Shapes:")
print("  input_ids:", batch["input_ids"].shape)
print("  attention_mask:", batch["attention_mask"].shape)
print("  doc_start_mask:", batch["doc_start_mask"].shape)

decoded = tokenizer.batch_decode(batch["input_ids"])
print("Hasil decode:")
print(decoded[0])
print("Penanda awal dokumen (sample 50 pertama saja):")
print(batch["doc_start_mask"][0][:50])  # first 50 positions