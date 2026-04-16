import os
import torch
import json
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm

# ============================================================
# ⚙️ CONFIG & PATHS
# ============================================================
_HOME = os.path.expanduser('~')
CPT_05B_PATH = os.path.join(_HOME, 'Testing', 'output', 'qwen_cpt_v3_final')
CPT_05B_V2_PATH = os.path.join(_HOME, 'Testing', 'output', 'qwen_cpt_05b_v2_final')

MODELS_TO_TEST = {
    "Base Model":      {"path": "Qwen/Qwen2.5-0.5B"},
    "Instruct Model":  {"path": "Qwen/Qwen2.5-0.5B-Instruct"},
    "CPT Model":       {"path": CPT_05B_PATH},
    "CPT Model (v2)":  {"path": CPT_05B_V2_PATH},
}

# ============================================================
# 📝 PERTANYAAN (Knowledge & Policy Test)
# ============================================================
QUESTIONS = [
    # --- Singkatan & Definisi ---
    "Apa kepanjangan dari BLT?",
    "Apa kepanjangan dari PKH?",
    "Apa kepanjangan dari BPNT?",
    "Apa kepanjangan dari KIP?",
    "Apa yang dimaksud dengan kemiskinan ekstrem?",
    
    # --- Data Nasional ---
    "Berapa jumlah penduduk miskin di Indonesia pada tahun 2024?",
    "Berapa persentase kemiskinan di Indonesia pada tahun 2024?",
    
    # --- Jawa Timur ---
    "Berapa jumlah kabupaten dan kota di Provinsi Jawa Timur?",
    "Berapa jumlah kabupaten di Jawa Timur?",
    "Berapa jumlah kota di Jawa Timur?",
    "Sebutkan ibu kota Provinsi Jawa Timur?",
    
    # --- Malang Raya ---
    "Berapa jumlah kecamatan di Kabupaten Malang?",
    "Berapa jumlah desa di Kabupaten Malang?",
    "Berapa jumlah kecamatan di Kota Malang?",
    "Berapa jumlah kecamatan di Kota Batu?",
    
    # --- Bantuan Sosial ---
    "Apa tujuan utama program BLT?",
    "Siapa yang berhak menerima PKH?",
    "Apa fungsi Kartu Indonesia Pintar (KIP)?",
    "Apa fungsi BPNT bagi masyarakat?",
    
    # --- Administratif ---
    "Apa perbedaan antara kabupaten dan kota di Indonesia?",
    "Apa itu provinsi dalam sistem pemerintahan Indonesia?",
    
    # --- Data Tambahan ---
    "Berapa jumlah provinsi di Indonesia saat ini?",
    "Provinsi apa yang memiliki jumlah penduduk terbanyak di Indonesia?",
]

# ============================================================
# 🛠️ GENERATION ENGINE
# ============================================================
def run_generative_test(name, config):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if not os.path.exists(config["path"]) and "Qwen" not in config["path"]:
        print(f"⚠️ Skip {name}: Path tidak ditemukan")
        return None

    print(f"\n🚀 Memuat Model: {name}...")
    tok = AutoTokenizer.from_pretrained(config["path"])
    
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        config["path"], 
        torch_dtype=dtype, 
        device_map="auto"
    ).eval()

    model_results = []

    for q in tqdm(QUESTIONS, desc=f"Generating {name}"):
        # Template prompt agar model memberikan jawaban yang informatif
        prompt = f"Pertanyaan: {q}\nJawaban:"
        
        inputs = tok(prompt, return_tensors="pt").to(device)
        
        with torch.no_grad():
            output_tokens = model.generate(
                **inputs,
                max_new_tokens=150,      # Ditambah dikit biar bisa jelasin jenis bantuan
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                repetition_penalty=1.15, # Repetition ditingkatkan agar tidak looping
                pad_token_id=tok.eos_token_id
            )
        
        full_text = tok.decode(output_tokens[0], skip_special_tokens=True)
        answer = full_text.replace(prompt, "").strip()

        model_results.append({
            "pertanyaan": q,
            "jawaban_model": answer
        })

    del model
    torch.cuda.empty_cache()
    
    return {
        "model_name": name,
        "results": model_results
    }

# ============================================================
# 🏃 EXECUTION
# ============================================================
if __name__ == "__main__":
    all_logs = []

    for name, cfg in MODELS_TO_TEST.items():
        try:
            res = run_generative_test(name, cfg)
            if res:
                all_logs.append(res)
        except Exception as e:
            print(f"❌ Gagal memproses {name}: {e}")

    # Simpan ke JSON
    output_filename = "poverty_policy_test.json"
    with open(output_filename, "w", encoding="utf-8") as f:
        json.dump(all_logs, f, indent=4, ensure_ascii=False)

    print("\n" + "="*50)
    print(f"✅ EVALUASI SELESAI!")
    print(f"File hasil: {output_filename}")
    print("="*50)