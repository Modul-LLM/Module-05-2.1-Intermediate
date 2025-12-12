# Scraper provinsi indonesia melalui wikipedia

Kode ini adalah implementasi crawling halaman wikipedia seluruh provinsi indonesia yang dibahas di dalam modul.

## Petunjuk menjalankan kode

Ada tiga spider yang diimplementasi:
- `print_url` - scraper sederhana untuk print semua URL provinsi
- `prov_html_scraper` - parsing seluruh html dari halaman tiap provinsi 
- `provindo` - parsing hanya body saja dari halaman tiap provinsi

File [settings.py](./provinsi_wikipedia_scraper/settings.py) berisi konfigurasi, tapi yang terpenting adalah `ITEM_PIPELINES`.

Anda bisa komen saja setting itu misal tidak ingin menggunakan pipeline. Hanya ada satu pipeline yaitu pipeline yang menyimpan data dalam bentuk JSONL.

Untuk menjalankan scraper, gunakan perintah berikut (terminal harus berada dalam directory ini)
```sh
scrapy crawl <nama spider>
```

Jika anda tidak menggunakan pipeline tapi ingin menyimpan hasil crawling, gunakan perintah berikut
```sh
scrapy crawl <nama spider> -o </path/ke/file/untuk/menyimpan.jsonl>
```