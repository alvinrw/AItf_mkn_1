import os
import io
import re
import time
import hashlib
import requests
import urllib3
import trafilatura

try:
    import pdfplumber
    PDF_SUPPORT = True
except ImportError:
    PDF_SUPPORT = False
    print("[!] pdfplumber tidak ditemukan. Jalankan: pip install pdfplumber")

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# ============================================================
#  KONFIGURASI PATH — sesuaikan jika perlu
# ============================================================
BASE_DIR    = r"C:\Users\alvin\Documents\Coolyeah\BISMILLAHHH AITFF\CRAWL"
URL_FILE    = os.path.join(BASE_DIR, r"crawler-engine\Windows\output\crawler_url.txt")
OUTPUT_DIR  = os.path.join(BASE_DIR, "data_raw")

# Delay antar request (detik) — naikkan kalau sering kena block
REQUEST_DELAY = 1.0

# Timeout request (detik)
REQUEST_TIMEOUT = 20

# Jumlah retry kalau gagal
MAX_RETRIES = 2
# ============================================================

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    )
}


def load_urls(path: str) -> list[str]:
    """Baca file URL list. Support: satu URL per baris, atau baris berisi metadata lain."""
    urls = []
    if not os.path.exists(path):
        raise FileNotFoundError(f"File URL tidak ditemukan: {path}")

    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            # Ambil token yang bentuknya URL
            for token in line.split():
                if token.startswith("http://") or token.startswith("https://"):
                    urls.append(token)
                    break  # satu URL per baris

    print(f"[*] Total URL ditemukan: {len(urls)}")
    return urls


def fetch(url: str) -> tuple[str | None, bytes | None]:
    """
    Fetch URL dengan retry sederhana.
    Return: (html_text, None)  untuk halaman HTML
            (None, raw_bytes)  untuk file PDF
            (None, None)       kalau gagal
    """
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = requests.get(
                url,
                headers=HEADERS,
                verify=False,
                timeout=REQUEST_TIMEOUT,
                allow_redirects=True,
            )
            if resp.status_code == 200:
                ct = resp.headers.get("Content-Type", "").lower()
                # Deteksi PDF dari Content-Type ATAU ekstensi URL
                if "application/pdf" in ct or url.lower().endswith(".pdf"):
                    return None, resp.content   # kembalikan bytes mentah
                return resp.text, None          # kembalikan HTML teks
            print(f"    [!] HTTP {resp.status_code} (percobaan {attempt})")
        except Exception as e:
            print(f"    [!] Error fetch (percobaan {attempt}): {e}")
        time.sleep(1)
    return None, None


def extract_pdf(raw_bytes: bytes, url: str) -> tuple[str | None, str]:
    """
    Ekstrak teks dari PDF bytes menggunakan pdfplumber.
    Return: (teks_konten, judul)
    """
    if not PDF_SUPPORT:
        print("    [!] pdfplumber tidak tersedia, skip PDF.")
        return None, ""

    try:
        with pdfplumber.open(io.BytesIO(raw_bytes)) as pdf:
            pages_text = []
            for page in pdf.pages:
                t = page.extract_text()
                if t:
                    pages_text.append(t.strip())

        text = "\n\n".join(pages_text).strip()
        if len(text) < 100:
            return None, ""

        # Judul dari nama file di URL, bersihkan %20 dll
        raw_name = url.split("/")[-1].split("?")[0]
        title = re.sub(r"%[0-9A-Fa-f]{2}", " ", raw_name)   # decode %20 → spasi
        title = re.sub(r"\.pdf$", "", title, flags=re.IGNORECASE).strip()
        title = title or "PDF Document"

        return text, title

    except Exception as e:
        print(f"    [!] PDF parse error: {e}")
        return None, ""


def extract_html(html: str, url: str) -> tuple[str | None, str]:
    """Ekstrak konten + judul dari HTML menggunakan trafilatura."""
    text_md = trafilatura.extract(
        html,
        include_comments=False,
        include_tables=True,
        include_images=False,
        output_format="markdown",
        url=url,
        no_fallback=False,
    )

    meta = trafilatura.extract_metadata(html, default_url=url)
    title = (meta.title or "").strip() if meta else ""

    return text_md, title


def slugify(text: str, max_len: int = 60) -> str:
    """Buat nama file aman dari judul/URL."""
    text = re.sub(r"https?://[^/]+/", "", text)   # buang domain kalau dari URL
    text = re.sub(r"[^\w\s-]", "", text, flags=re.UNICODE)
    text = re.sub(r"[\s_-]+", "_", text).strip("_")
    return text[:max_len] or "artikel"


def url_to_source_type(url: str) -> str:
    """Tebak source_type dari URL supaya kompatibel dengan cleaner."""
    url_lower = url.lower()
    if any(k in url_lower for k in ["jurnal", "journal", "ejournal", "ojs", "research", "scholar"]):
        return "jurnal"
    if any(k in url_lower for k in ["news", "berita", "kompas", "detik", "tribun", "liputan6", "cnbc", "cnn"]):
        return "berita"
    if any(k in url_lower for k in ["blog", "medium", "wordpress", "blogspot"]):
        return "blog"
    if any(k in url_lower for k in ["wikipedia"]):
        return "wikipedia"
    return "web"


def build_md(title: str, url: str, content_md: str) -> str:
    """Susun format Markdown yang kompatibel dengan data_cleaner_v2.py."""
    source_type = url_to_source_type(url)
    safe_title  = title.replace('"', "'")   # hindari karakter " yang merusak YAML

    lines = [
        "---",
        f'title: "{safe_title}"',
        f"url: {url}",
        f"source_type: {source_type}",
        "---",
        "",
        f"# {title}",
        "",
        content_md.strip(),
    ]
    return "\n".join(lines)


def already_scraped(url: str, output_dir: str) -> bool:
    """Cek apakah URL sudah pernah discrape (berdasarkan isi file .md yang ada)."""
    for fname in os.listdir(output_dir):
        if fname.endswith(".md"):
            fpath = os.path.join(output_dir, fname)
            try:
                with open(fpath, "r", encoding="utf-8") as f:
                    head = f.read(500)
                if f"url: {url}" in head:
                    return True
            except Exception:
                pass
    return False


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    urls = load_urls(URL_FILE)

    saved   = 0
    skipped = 0
    failed  = 0

    for idx, url in enumerate(urls, start=1):
        print(f"\n[{idx}/{len(urls)}] {url}")

        # Skip kalau sudah ada
        if already_scraped(url, OUTPUT_DIR):
            print("    [~] Sudah pernah discrape, skip.")
            skipped += 1
            continue

        # ── Fetch ──────────────────────────────────────────────────────────
        html, raw_bytes = fetch(url)

        if html is None and raw_bytes is None:
            print("    [x] Gagal fetch.")
            failed += 1
            continue

        # ── Ekstrak konten ─────────────────────────────────────────────────
        if raw_bytes is not None:
            # Cabang PDF
            content_md, title = extract_pdf(raw_bytes, url)
            if not content_md:
                print("    [x] PDF kosong atau gagal diparse, skip.")
                failed += 1
                continue

        else:
            # Cabang HTML
            content_md, title = extract_html(html, url)
            if not content_md or len(content_md.strip()) < 100:
                print("    [x] Konten terlalu pendek atau kosong, skip.")
                failed += 1
                continue

        # ── Judul fallback ke URL slug ─────────────────────────────────────
        if not title:
            title = slugify(url)

        # ── Buat nama file ─────────────────────────────────────────────────
        slug     = slugify(title)
        url_hash = hashlib.md5(url.encode()).hexdigest()[:6]
        filename = f"{slug}_{url_hash}.md"
        filepath = os.path.join(OUTPUT_DIR, filename)

        # ── Tulis file ─────────────────────────────────────────────────────
        md_content = build_md(title, url, content_md)
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(md_content)

        print(f"    [v] Disimpan: {filename}  |  judul: {title[:55]}")
        saved += 1

        time.sleep(REQUEST_DELAY)

    print("\n" + "=" * 60)
    print(f"[DONE] Selesai scraping!")
    print(f"       Disimpan  : {saved}")
    print(f"       Dilewati  : {skipped}  (sudah ada)")
    print(f"       Gagal     : {failed}")
    print(f"       Output    : {OUTPUT_DIR}")
    print("=" * 60)
    print("\nJalankan berikutnya:")
    print(f"  python data_cleaner_v2.py")


if __name__ == "__main__":
    main()