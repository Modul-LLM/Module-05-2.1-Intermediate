import re
import trafilatura
import unicodedata

def clean_wikipedia_text(text):
    if not text or not isinstance(text, str):
        return ""
    
    # teks yang bisa ikut ter-extract dari struktur konten wikipedia.
    text = re.sub(r'\[\d+\]', '', text)
    text = re.sub(r'\[butuh rujukan\]', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\[butuh klarifikasi\]', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\[sunting\]', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\[sunting \| sunting sumber\]', '', text, flags=re.IGNORECASE)
    
    # artifak teks markup wikipedia
    text = re.sub(r'\{\{[^}]+\}\}', '', text)
    text = re.sub(r'\[\[([^\]|]+\|)?([^\]]+)\]\]', r'\2', text)
    
    # menghilangkan artefak html dan tag
    text = re.sub(r'&nbsp;', ' ', text)
    text = re.sub(r'&[a-z]+;', '', text)
    text = re.sub(r'<[^>]+>', '', text)
    
    # menghilangkan teks dari navigasi
    text = re.sub(r'^(lihat pula|referensi|pranala luar|bacaan lebih lanjut):?\s*$', '', text, flags=re.MULTILINE | re.IGNORECASE)
    
    # normalisasi spasi dan newline
    text = re.sub(r'\n\s*\n\s*\n+', '\n\n', text)  # Max 2 consecutive newlines
    text = re.sub(r'[ \t]+', ' ', text)  # Multiple spaces to single space
    text = re.sub(r' \n', '\n', text)  # Remove trailing spaces
    text = re.sub(r'\n ', '\n', text)  # Remove leading spaces
    
    # menghilangkan bullet points untuk list
    text = re.sub(r'^\s*[•·∙▪▫■□●○◆◇★☆→⇒►▸]\s*', '', text, flags=re.MULTILINE)
    
    # normalisasi unicode
    text = unicodedata.normalize('NFKC', text)
    
    # buang kurung yang kosong
    text = re.sub(r'\(\s*\)', '', text)
    text = re.sub(r'\[\s*\]', '', text)
    
    # pastikan tanda baca spasinya benar
    text = re.sub(r'\s+([.,;:!?])', r'\1', text)
    text = re.sub(r'([.,;:!?])([A-Za-z])', r'\1 \2', text)
    
    # buang tanda baca di luar tempat
    text = re.sub(r'^\s*[.,;:]\s*$', '', text, flags=re.MULTILINE)
    
    # strip untuk menghilangkan spasi di awal dan akhir teks
    text = text.strip()
    
    return text

with open("data/nasi_uduk.html", encoding="utf8") as f:
    nasi_uduk_html = f.read()
    
text_content = trafilatura.extract(nasi_uduk_html, output_format="txt")
text_content = clean_wikipedia_text(text_content)

print(text_content)