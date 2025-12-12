from datasets import load_dataset, get_dataset_config_names, get_dataset_config_info

# dataset multibahasa biasanya memisahkan setiap bahasanya
# ke dalam konfigurasi terpisah
# dalam kasus ini, kita bisa  terlebih dahulu mengecek konfigurasi apa saja yang tersedia
# lalu mengecek informasi dataset yang tersedia untuk konfigurasi tersebut

configs = get_dataset_config_names("omarkamali/wikipedia-monthly")
print(configs)
# Output:
# ['20250701.ab', '20250701.ace', '20250701.ady', '20250701.af', '20250701.ak', '20250701.als',...
# ... 'latest.yo', 'latest.za', 'latest.zea', 'latest.zgh', 'latest.zh', 'latest.zu', 'latest.rki']
# karena setiap folder ternyata dijadikan konfigurasi tersendiri, jadi untuk data terbaru
# digunakan nilai "latest.id"

# selanjutnya kita bisa melihat ada informasi lainnya dalam suatu konfigurasi dataset,
# misalnya split apa saja yang tersedia
print(get_dataset_config_info("omarkamali/wikipedia-monthly", "latest.id"))
# Output:
# DatasetInfo(description='', citation='', homepage='', ...

# dengan mengecek dataset explorer pada huggingface kita sudah menemukan
# kalau split train menyimpan semua data, jadi cukup menggunakan itu saja
# WARNING: kode di bawah ini akan download sekitar 2GB data,
# sebaiknya copy kode ini lalu jalankan di google colab
data = load_dataset("omarkamali/wikipedia-monthly", "latest.id", split="train")