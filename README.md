# Hands on modul 2.1

## Petunjuk setup
### Rute 1: Menggunakan uv
Pastikan anda sudah menginstall uv. Silahkan ikuti petunjuk instalasinya pada [link ini](https://docs.astral.sh/uv/getting-started/installation/).

Pertama, buat sebuah environment uv dengan perintah
```sh
uv init
```

Kemudian anda bisa langsung install library yang dibutuhkan:
```sh
uv add datasets transformers trl trafilatura scrapy
```

Untuk menjalankan sebuah script:
```sh
uv run /path/ke/script.py
```
### Rute 2: Menggunakan pip
Pertama, buat sebuah virtual environment  dengan perintah
```sh
python -m venv env # akan membuat virtual environment yang disimpan dalam ./env
```

Kemudian anda perlu mengaktifkan virtual environment yang sudah dibuat.
```sh
# macos/linux
./env/scripts/activate
# windows
./env/Scripts/activate.bat
```

Kemudian anda bisa langsung install library yang dibutuhkan:
```
pip install datasets transformers trl trafilatura scrapy
```

Untuk menjalankan sebuah script (pastikan sudah mengaktifkan virtual environment):
```
python /path/ke/script.py
```

## Penjelasan kode yang tersedia
1. [download_dataset.py](./handson/download_dataset.py)
2. [provinsi_wikipedia_scraper](./handson/provinsi_wikipedia_scraper/) - project scrapy untuk kode scraper yang berada dalam modul.
3. [text_extraction.py](./handson/text_extraction.py) - Kode untuk text extraction. By default menggunakan data [nasi_uduk.html](./data/nasi_uduk.html)
4. [prebatching_dataloader.py](./handson/prebatching_dataloader.py) - Kode untuk menyiapkan data dengan melakukan batching dan tokenization di awal untuk nanti diload menggunakan dataloader.
5. [chat_template_example.py](./handson/chat_template_example.py) - Kode untuk mengaplikasikan chat template pada data instruction tuning.
6. [train_tokenizer.py](./handson/train_tokenizer.py) - Kode untuk melatih tokenizer
7. Contoh kode-kode untuk melakuan training:
    - Pretraining (train_tokenizer.py)
    - Post training
        - Instruction tuning (sft_simple.py)
        - Preference alignment (dpo_simple.py)

## Tantangan
Dari setiap contoh di atas, coba susun sebuah pipeline untuk:
- Crawling data tanya jawab, bebas misal dari brainly, stackoverflow, dan sejenisnya
- Bersihkan dan jadikan bentuk data instruction tuning. Ikuti saja format alpaca.