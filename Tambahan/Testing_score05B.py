import os, gc, json, re, math, argparse, torch
from typing import List, Dict
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset, get_dataset_config_names

# ============================================================
# CONFIG (OPTIMIZED FOR 0.5B)
# ============================================================
DEVICE         = "cuda" if torch.cuda.is_available() else "cpu"
MAX_PPL_TOKENS = 512
DEFAULT_BATCH  = 32

print("Fetching and filtering MMLU subjects...")
all_configs = get_dataset_config_names("cais/mmlu")
MMLU_SUBJECTS = [s for s in all_configs if s not in ['all', 'auxiliary_train']]
print(f"Total MMLU subjects to test: {len(MMLU_SUBJECTS)}")

MMLU_SAMPLES_PER_SUBJECT = None
XCOPA_SAMPLES = None  # None = semua (500 test items)

_HOME = os.path.expanduser("~") 

# Alamat Model di Server User
CPT_MODEL_PATH = os.path.join(_HOME, "Testing", "output", "qwen_cpt_05b_v2_final")

MODELS_TO_TEST = {
    "Base Model (0.5B)": {
        "path": "Qwen/Qwen2.5-0.5B",
        "is_instruct": False
    },
    "CPT Model (0.5B)": {
        "path": CPT_MODEL_PATH,
        "is_instruct": False
    },
}
# ============================================================
# LOAD / UNLOAD
# ============================================================
def load_model(path: str):
    print(f"Loading model from: {path}")
    tok = AutoTokenizer.from_pretrained(path, use_fast=False)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    
    # 0.5B sangat ringan, bisa pakai float16/bfloat16 dengan aman
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype, device_map="auto")
    print(f"  Loaded in {dtype}")
    return model.eval(), tok

def unload(model):
    del model; gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()

# ============================================================
# EVALUATION LOGIC
# ============================================================
def compute_perplexity(model, tok, texts: List[str], batch_size: int) -> float:
    total_nll, total_tokens = 0.0, 0
    for i in tqdm(range(0, len(texts), batch_size), desc="  PPL", leave=False):
        enc = tok(texts[i:i+batch_size], return_tensors="pt", padding=True,
                  truncation=True, max_length=MAX_PPL_TOKENS).to(DEVICE)
        labels = enc["input_ids"].clone()
        labels[enc["attention_mask"] == 0] = -100
        with torch.no_grad():
            outputs = model(**enc, labels=labels)
            loss = outputs.loss.item()
        valid = (labels != -100).sum().item()
        total_nll += loss * valid; total_tokens += valid
    return math.exp(total_nll / total_tokens) if total_tokens > 0 else float('inf')

def score_choices_loglikelihood(model, tok, prompt: str, choices: List[str]) -> int:
    scores = []
    for choice in choices:
        text = prompt + " " + choice
        enc  = tok(text, return_tensors="pt", truncation=True, max_length=600).to(DEVICE)
        with torch.no_grad():
            outputs = model(**enc, labels=enc["input_ids"])
            loss = outputs.loss.item()
        scores.append(-loss)
    return int(torch.tensor(scores).argmax())

def evaluate_mcq(model, tok, items: List[Dict], desc="MCQ") -> float:
    if not items: return 0.0
    correct = 0
    for item in tqdm(items, desc=f"  {desc}", leave=False):
        prompt = f"{item['question']}\n\n" + "\n".join([f"{l}. {c}" for l, c in zip("ABCD", item['choices'])]) + "\nAnswer:"
        pred_idx = score_choices_loglikelihood(model, tok, prompt, item["choices"])
        if pred_idx == item["answer_idx"]:
            correct += 1
    return correct / len(items)

def evaluate_xcopa(model, tok, items: List[Dict]) -> float:
    """XCOPA binary: pilih choice1 atau choice2 yang lebih masuk akal."""
    if not items: return 0.0
    correct = 0
    for item in tqdm(items, desc="  XCOPA-ID", leave=False):
        prompt = item["question"]  # premise
        pred_idx = score_choices_loglikelihood(model, tok, prompt, item["choices"])
        if pred_idx == item["answer_idx"]:
            correct += 1
    return correct / len(items)

# ============================================================
# MAIN
# ============================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_domain",  required=True, help="Path ke json file domain (list of {question, answer})")
    parser.add_argument("--dataset_general", required=True, help="Path ke json file general (list of {question, answer})")
    args = parser.parse_args()

    # Memuat dataset testing (JSON format list of dict)
    try:
        with open(args.dataset_domain, encoding="utf-8") as f:
            domain_texts = [f"{x['question']} {x['answer']}" for x in json.load(f)]
        with open(args.dataset_general, encoding="utf-8") as f:
            general_texts = [f"{x['question']} {x['answer']}" for x in json.load(f)]
    except Exception as e:
        print(f"Gagal memuat dataset: {e}")
        return

    # Load MMLU
    print(f"Loading all {len(MMLU_SUBJECTS)} MMLU subjects...")
    mmlu_all_items = []
    for subj in tqdm(MMLU_SUBJECTS, desc="Loading MMLU"):
        try:
            ds = load_dataset("cais/mmlu", subj, split="test")
            samples = list(ds)[:MMLU_SAMPLES_PER_SUBJECT] if MMLU_SAMPLES_PER_SUBJECT else list(ds)
            for x in samples:
                mmlu_all_items.append({
                    "question": x["question"],
                    "choices":  x["choices"],
                    "answer_idx": x["answer"]
                })
        except Exception as e:
            print(f"  Error loading {subj}: {e}")

    # Load XCOPA (Indonesian)
    print("Loading XCOPA (Indonesian)...")
    xcopa_ds = load_dataset("xcopa", "id", split="test")
    xcopa_items = []
    for x in (list(xcopa_ds)[:XCOPA_SAMPLES] if XCOPA_SAMPLES else list(xcopa_ds)):
        xcopa_items.append({
            "question":   x["premise"],
            "choices":    [x["choice1"], x["choice2"]],
            "answer_idx": x["label"]   # 0 atau 1
        })
    print(f"  {len(xcopa_items)} XCOPA items loaded")

    results = {}
    for name, cfg in MODELS_TO_TEST.items():
        # Cek apakah path lokal ada atau ini adalah model dari HF Hub
        if not os.path.exists(cfg["path"]) and "/" not in cfg["path"]:
            print(f"  Skipping {name}, path not found: {cfg['path']}")
            continue

        print(f"\n" + "="*50)
        print(f"TESTING MODEL: {name}")
        print("="*50)

        try:
            model, tok = load_model(cfg["path"])

            res = {
                "ppl_domain":  compute_perplexity(model, tok, domain_texts, DEFAULT_BATCH),
                "ppl_general": compute_perplexity(model, tok, general_texts, DEFAULT_BATCH),
                "mmlu":        evaluate_mcq(model, tok, mmlu_all_items, "MMLU Full") * 100,
                "xcopa_id":    evaluate_xcopa(model, tok, xcopa_items) * 100,
            }
            results[name] = res
            unload(model)
        except Exception as e:
            print(f"Error saat mengetes {name}: {e}")

    # Final Result Table
    print("\n" + "="*110)
    print(f"{'Model Name':<22} | {'PPL Dom':<10} | {'PPL Gen':<10} | {'MMLU (Full)':<15} | {'XCOPA-ID':<10}")
    print("-" * 110)
    for n, r in results.items():
        print(f"{n:<22} | {r['ppl_domain']:<10.2f} | {r['ppl_general']:<10.2f} | {r['mmlu']:<14.2f}% | {r['xcopa_id']:<10.2f}%")
    print("="*110)

    with open("evaluation_05b_summary.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nHasil lengkap disimpan di evaluation_05b_summary.json")

if __name__ == "__main__":
    main()
