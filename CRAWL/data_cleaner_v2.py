import json
import os
import re
import hashlib
import glob

class DataCleanerV2:
    def __init__(self, input_dir="data_raw", output_file="data_training_cpt_v2.jsonl"):
        current_dir = os.path.dirname(os.path.abspath(__file__))
        self.input_dir = os.path.join(current_dir, input_dir)
        self.output_file = os.path.join(current_dir, output_file)

        self.tokenizer = None
        self.model_id = "Qwen/Qwen3.5-9B" # Kita pakai Qwen2.5 (kompatibel Qwen 3.5 secara general token)
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        try:
            from transformers import AutoTokenizer
            print(f"[*] Memuat Tokenizer lokal/HuggingFace ({self.model_id})...")
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_id, trust_remote_code=True)
            print("[*] Tokenizer siap digunakan untuk menghitung token!")
        except Exception as e:
            print(f"[!] Tokenizer gagal dimuat (mungkin blm install 'transformers'): {e}")

        self.noise_patterns = [
            r"Facebook", r"Twitter", r"WhatsApp", r"Telegram", r"Instagram",
            r"Follow us", r"Share this", r"Bagikan artikel", r"Bagikan ke",
            r"Klik di sini", r"Baca Juga[:\s]*", r"Artikel Terkait[:\s]*",
            r"Post Selanjutnya[:\s]*", r"Lihat Komentar", r"Tulis Komentar",
            r"Copyright.*?Reserved", r"All Rights Reserved",
            r"Powered by \S+", r"©\s*\d{4}.*",
            r"Skip to content", r"Quick Menu", r"Daftar Isi",
            r"Back to top", r"Kembali ke atas",
            r"Home\s*[>|•]", r"Beranda\s*[>|•]",
            r"Menu\s+(Utama|Navigasi)",
            r"Tags?:", r"Kategori:\s*\w+", r"Label:",
            r"Edit(ed)?(\s+by)?:?",
            r"QUICK MENU", r"EDITORIAL TEAM", r"PEER REVIEW",
            r"AUTHOR GUIDELINES", r"PUBLICATION ETHICS",
            r"View My Stats", r"ISSN \d+-\d+",
            r"\(?\s*[A-Za-z]{2,4}\s*\)", 
            r"\d+\.?\d*\s*(view|like|share|komentar|comment|pembaca|dibaca)s?",
            r"\b[a-zA-Z]{3,}(?:,[a-zA-Z]{3,}){2,}\b"
        ]

    def _strip_markdown(self, text):
        text = re.sub(r'\[([^\]]+)\]\([^\)]+\)', r'\1', text)
        text = re.sub(r'!\[([^\]]*)\]\([^\)]+\)', r'', text)
        text = re.sub(r'\*\*(.*?)\*\*', r'\1', text)
        text = re.sub(r'\*(.*?)\*', r'\1', text)
        text = re.sub(r'_(.*?)_', r'\1', text)
        text = re.sub(r'^>\s*\[!.*\]\s*$', '', text, flags=re.MULTILINE)
        text = re.sub(r'^>\s*', '', text, flags=re.MULTILINE)
        return text

    def _read_markdown(self, filepath):
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                raw = f.read()
        except: 
            return None, None
        
        if not raw.startswith('---'): 
            return {}, raw.strip()
            
        parts = raw.split('---', 2)
        if len(parts) < 3: 
            return {}, raw.strip()

        frontmatter_str = parts[1].strip()
        body = parts[2].strip()

        metadata = {}
        for line in frontmatter_str.split('\n'):
            if ':' in line:
                key, _, val = line.partition(':')
                metadata[key.strip()] = val.strip().strip('"').strip("'")
                
        body = re.sub(r'^#\s+.*$', '', body, flags=re.MULTILINE)
        body = re.sub(r'^#+\s+', '', body, flags=re.MULTILINE)
        
        body = self._strip_markdown(body)
        return metadata, body

    def clean_text(self, text, title=''):
        if title:
            safe_title = re.escape(title[:60])
            text = re.sub(safe_title, ' ', text, flags=re.IGNORECASE)
            
        for pattern in self.noise_patterns:
            text = re.sub(pattern, ' ', text, flags=re.IGNORECASE)
            
        text = re.sub(r'<[^>]+>', ' ', text)
        text = re.sub(r'http\S+|www\.\S+', '', text)
        text = re.sub(r'[^\w\s\.,;:()\-\'"!?/]', ' ', text)
        
        sentences = re.split(r'(?<=[.!?])\s+', text)
        unique_sents = []
        seen_sents = set()
        
        for sent in sentences:
            sent = sent.strip()
            if not sent: continue
            
            fp = re.sub(r'\s+', '', sent.lower())
            
            if len(sent) > 80:
                if fp in seen_sents: continue
                seen_sents.add(fp)
            unique_sents.append(sent)
                
        text = ' '.join(unique_sents)
        text = re.sub(r'\s+', ' ', text)
        return text.strip()

    def is_garbage(self, text):
        if not text or len(text) < 100: return True, "teks kosong/terlalu pendek"
        non_print = sum(1 for c in text if ord(c) < 32 and c not in '\n\t\r ')
        if non_print / len(text) > 0.05: return True, "karakter binary"
        alpha = sum(1 for c in text if c.isalpha())
        if alpha / len(text) < 0.30: return True, "rasio huruf rendah"
        digits = sum(1 for c in text if c.isdigit())
        if digits / len(text) > 0.25: return True, "terlalu banyak angka"
        return False, ""

    def process_all(self):
        files = glob.glob(os.path.join(self.input_dir, '*.md')) + glob.glob(os.path.join(self.input_dir, '*.json'))
        print(f"[*] Menjalankan V2 Cleaner: Ditemukan {len(files)} file untuk dibersihkan.")

        seen_hashes = set()
        saved = 0
        skipped = 0
        total_tokens = 0
        
        clean_out_dir = os.path.join(os.path.dirname(self.output_file), 'data_clean')
        os.makedirs(clean_out_dir, exist_ok=True)
        
        with open(self.output_file, 'w', encoding='utf-8') as outfile:
            for filepath in files:
                filename = os.path.basename(filepath)
                
                if filename.endswith('.md'):
                    metadata, raw_content = self._read_markdown(filepath)
                    if not raw_content: 
                        skipped += 1
                        continue
                    title = metadata.get('title', 'Tanpa Judul')
                    source_type = metadata.get('source_type', '')
                    url = metadata.get('url', '')
                else:
                    try:
                        with open(filepath, 'r', encoding='utf-8') as f: data = json.load(f)
                        raw_content = data.get('content', '')
                        title = data.get('metadata', {}).get('title', 'Tanpa Judul')
                        source_type = data.get('metadata', {}).get('source_type', '')
                        url = data.get('metadata', {}).get('url', '')
                    except: 
                        skipped +=1
                        continue

                garbage, reason = self.is_garbage(raw_content)
                if garbage:
                    print(f"[x] SKIP (garbage - {reason}): {filename[:55]}")
                    skipped += 1
                    continue
                
                clean_content = self.clean_text(raw_content, title=title)
                
                fp = hashlib.md5(clean_content.lower().encode()).hexdigest()
                if fp in seen_hashes: 
                    print(f"[x] SKIP (Duplikat Fingerprint): {title[:55]}")
                    skipped += 1
                    continue
                seen_hashes.add(fp)
                
                if len(clean_content) > 350:
                    teks_gabungan = f"Judul: {title}\n\n{clean_content}"
                    
                    token_count = 0
                    if self.tokenizer:
                        tokens = self.tokenizer.encode(teks_gabungan)
                        token_count = len(tokens)
                        total_tokens += token_count
                        
                    entry = {
                        "text": teks_gabungan,
                        "source_type": source_type,
                        "url": url,
                        "token_count": token_count
                    }
                    outfile.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    
                    # FORMAT MD DENGAN PARAGRAF
                    safe_title = "".join([c for c in title if c.isalnum() or c.isspace()]).strip()[:50].replace(' ', '_')
                    if not safe_title: safe_title = f"artikel_{saved}"
                    
                    md_path = os.path.join(clean_out_dir, f"{safe_title}.md")
                    with open(md_path, 'w', encoding='utf-8') as tf:
                        tf.write("---\n")
                        tf.write(f"title: \"{title}\"\n")
                        tf.write(f"url: {url}\n")
                        tf.write(f"source_type: {source_type}\n")
                        tf.write("---\n\n")
                        tf.write(f"# {title}\n\n")
                        
                        readable_content = clean_content.replace('. ', '.\n\n')
                        tf.write(readable_content)
                        
                    saved += 1
                    print(f"[v] Saved: {title[:55]}")
                else:
                    print(f"[x] SKIP (Terlalu pendek setelah dibersihkan): {title[:55]}")
                    skipped += 1
                    
        print(f"\n=========================================================")
        print(f"[DONE] Selesai membersihkan file!")
        print(f"[DONE] Sukses Disimpan : {saved} dokumen")
        print(f"[DONE] Total Token Qwen: {total_tokens} tokens")
        print(f"[DONE] File JSONL      : {self.output_file}")
        print(f"[DONE] File Teks (.md) : Folder '{clean_out_dir}' (Buka dengan preview Markdown)")

if __name__ == "__main__":
    cleaner = DataCleanerV2()
    cleaner.process_all()
