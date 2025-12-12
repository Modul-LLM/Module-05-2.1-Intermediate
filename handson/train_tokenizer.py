from datasets import load_dataset
from transformers import AutoTokenizer
import os


# kita gunakan dataset dari huggingface saja, yang penting bahasa indonesia
dataset = load_dataset(
    "id_newspapers_2018", split="train[:10000]"
)  # batasin aja 10k sampel buat contoh


# kita pakai tokenizer model lain, yaitu qwen3
# tujuannya agar special tokens dan pengaturan lain dari tokenizer asalnya
# yang ingin kita gunakan tidak perlu dibuat ulang
base_tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-Instruct-2507")


# iterator untuk mendapatkan 1 batch teks untuk melatih tokenizer
def batch_iterator(batch_size=1000):
    for i in range(0, len(dataset), batch_size):
        batch = dataset[i : i + batch_size]
        # ini perlu diatur kalau struktur di datasetnya berbeda
        yield batch["text"] if "text" in batch else batch["content"]


# Training tokenizer
new_tokenizer = base_tokenizer.train_new_from_iterator(
    text_iterator=batch_iterator(),
    vocab_size=32000,  # diatur saja sesuai vocabulary size yang diinginkan
    min_frequency=2,  # berapa kali 2 byte harus muncul berdampingan untuk dianggap pair, 2 sudah oke untuk nilai awal
)


# simpan tokenizernya
output_dir = "./indonesian_tokenizer"
os.makedirs(output_dir, exist_ok=True)
new_tokenizer.save_pretrained(output_dir)
print(f"Tokenizer tersimpan ke folder {output_dir}")


# harusnya tidak perlu, tapi ini sekalian ilustrasi
# bagaimana cara make tokenizer yang udah disimpen


new_tokenizer = AutoTokenizer.from_pretrained("./indonesian_tokenizer")


# tes tokenizernya
test_text = "Selamat pagi! Bagaimana kabar Anda hari ini?"
tokens = new_tokenizer.encode(test_text)
decoded = new_tokenizer.decode(tokens)


print("\n=== Tes tokenizer ===")
print(f"Original: {test_text}")
print(f"Tokens: {tokens}")
print(f"Decoded: {decoded}")
print(f"Vocab size: {new_tokenizer.vocab_size}")
