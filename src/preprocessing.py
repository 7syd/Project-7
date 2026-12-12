import re
import html
import unicodedata

def clean_text(text):
    text = str(text)
    text = html.unescape(text)
    text = unicodedata.normalize('NFKC', text)
    text = text.lower()

    text = re.sub(r'https?://\S+|www\.\S+', ' ', text)
    text = re.sub(r'@\w+', ' ', text)
    text = re.sub(r'#(\w+)', r'\1', text)
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()

    return text