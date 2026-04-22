import re
import sys
import math
import warnings
warnings.filterwarnings("ignore")

import logging
logging.disable(logging.WARNING)

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# ─────────────────────────────────────────────
# 🔹 LOAD MODEL
# ─────────────────────────────────────────────
print("⏳ Loading model...")

embedding_model = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)

print("✅ Model loaded!\n")

# ─────────────────────────────────────────────
# 🔹 LOAD DB
# ─────────────────────────────────────────────
def load_db():
    try:
        return Chroma(
            persist_directory="chroma_db",
            embedding_function=embedding_model
        )
    except Exception:
        print("❌ Run ingest.py first")
        sys.exit(1)

db = load_db()

# ─────────────────────────────────────────────
# 🔹 SYNONYM NORMALIZATION
# ─────────────────────────────────────────────
synonyms = {
    "peeing a lot": "frequent urination",
    "urinating often": "frequent urination",
    "very thirsty": "thirst",
    "tired": "fatigue",
    "no energy": "fatigue",
    "lightheaded": "dizziness",
    "mouth dry": "dry mouth",
    "pee dark": "dark urine",
    "pale": "pale skin",
    "can't breathe": "shortness of breath",
    "short of breath": "shortness of breath",
    "losing weight": "weight loss",
    "headaches": "headache",
}

# Multi-word phrases to preserve during tokenization
phrases = [
    "dark urine", "shortness of breath", "chest pain",
    "dry mouth", "frequent urination", "pale skin",
    "blurred vision", "low urine output", "weight loss"
]

# ─────────────────────────────────────────────
# 🔹 KNOWLEDGE BASE
# ─────────────────────────────────────────────
disease_map = {
    "Diabetes": [
        "frequent urination", "thirst",
        "weight loss", "fatigue", "blurred vision", "hunger"
    ],
    "Anemia": [
        "fatigue", "pale skin",
        "dizziness", "weakness", "shortness of breath"
    ],
    "Dehydration": [
        "dry mouth", "dark urine",
        "thirst", "fatigue", "dizziness", "low urine output"
    ],
    "Hypertension": [
        "headache", "blurred vision",
        "dizziness", "chest pain", "nausea"
    ]
}

# IDF-based weights (rarer symptoms = more discriminative)
symptom_freq = {}
for symptoms in disease_map.values():
    for s in symptoms:
        symptom_freq[s] = symptom_freq.get(s, 0) + 1

def idf_weight(symptom):
    total = len(disease_map)
    freq = symptom_freq.get(symptom, 1)
    return round(math.log(total / freq) + 1, 3)

# Strong critical signals per disease
critical = {
    "Diabetes": ["frequent urination", "weight loss"],
    "Anemia": ["pale skin", "shortness of breath"],
    "Dehydration": ["dark urine", "dry mouth"],
    "Hypertension": ["chest pain", "headache"]
}

# ─────────────────────────────────────────────
# 🔹 TRIAGE
# ─────────────────────────────────────────────
def triage(query):
    urgent = ["chest pain", "fainting", "confusion", "unconscious", "shortness of breath", "can't breathe"]
    if any(k in query for k in urgent):
        return "⚠️  URGENT — Seek immediate medical attention"
    return "🟢 Non-urgent — Schedule a doctor visit"

# ─────────────────────────────────────────────
# 🔹 NEXT STEP MAP
# ─────────────────────────────────────────────
next_steps = {
    "Diabetes": "👉 HbA1c test + Fasting blood glucose + Kidney function test",
    "Anemia": "👉 CBC (Complete Blood Count) + Hemoglobin test",
    "Dehydration": "👉 Drink ORS / fluids immediately; check electrolytes if severe",
    "Hypertension": "👉 Check BP (target < 120/80); ECG if chest pain present"
}

# ─────────────────────────────────────────────
# 🔹 FOLLOW-UP SUGGESTION
# ─────────────────────────────────────────────
def follow_up(disease, matched_symptoms):
    remaining = [s for s in disease_map[disease] if s not in matched_symptoms]
    if remaining:
        return f"Do you also experience: {remaining[0]}?"
    return None

# ─────────────────────────────────────────────
# 🔹 MAIN LOOP
# ─────────────────────────────────────────────
print("=" * 50)
print("   MEDICAL AI — QUERY ENGINE")
print("   Type 'exit' or 'quit' to stop")
print("=" * 50)

context_history = ""  # Accumulates across turns for multi-turn support

while True:

    query = input("\nEnter symptoms: ").lower().strip()

    if query in ("exit", "quit"):
        print("👋 Goodbye. Stay healthy!")
        break

    if not query:
        print("⚠️ Please enter some symptoms.")
        continue

    # Clean punctuation
    query = re.sub(r"[^\w\s]", " ", query)

    # Apply synonyms
    for k, v in synonyms.items():
        if k in query:
            query = query.replace(k, v)

    # Ensure multi-word phrases are preserved
    for p in phrases:
        if p in query:
            query += " " + p  # reinforce in case tokenizer splits it

    # Accumulate context for multi-turn
    context_history += " " + query
    tokens = set(query.split())

    # ─── RETRIEVAL ───
    results = db.similarity_search(query, k=5)

    seen = set()
    unique = []
    for r in results:
        src = r.metadata.get("source")
        if src not in seen:
            unique.append(r)
            seen.add(src)

    results = unique[:3]
    combined_text = " ".join([r.page_content.lower() for r in results])

    # ─── SYMPTOM MATCHING ───
    def match_symptom(s):
        """Match multi-word or single-word symptoms"""
        return s in query if " " in s else s in tokens

    # ─── SCORING (IDF-weighted) ───
    scores = {}
    matched = {}

    for d, symptoms in disease_map.items():
        score = 0.0
        hits = []

        for s in symptoms:
            w = idf_weight(s)
            if match_symptom(s):
                score += 3.0 * w  # Direct query match
                hits.append(s)
            elif s in combined_text:
                score += 0.8 * w  # RAG context match

        scores[d] = score
        matched[d] = hits

    # ─── CRITICAL BOOST ───
    for d, keys in critical.items():
        for k in keys:
            if k in query:
                scores[d] += 2.0

    # ─── FILTER: Require at least 1 matched symptom ───
    # FIX: Removed aggressive 1.8 threshold that blocked valid single-symptom matches
    # FIX: Removed weak_symptom filter that incorrectly blocked Dehydration cases
    sorted_d = sorted(scores.items(), key=lambda x: x[1], reverse=True)

    filtered = []
    for d, s in sorted_d:
        hits = matched[d]
        if len(hits) == 0:
            continue  # Must have at least 1 direct match
        filtered.append((d, s))

    filtered = filtered[:2]

    # ─── SOFTMAX PROBABILITIES ───
    if scores:
        exp_s = {d: math.exp(s) for d, s in scores.items()}
        total_exp = sum(exp_s.values())
        probs = {d: round((exp_s[d] / total_exp) * 100, 1) for d in scores}
    else:
        probs = {d: 0.0 for d in disease_map}

    # ─────────── OUTPUT ───────────
    print("\n" + "=" * 50)
    print("   DIAGNOSIS RESULTS")
    print("=" * 50)

    if not filtered:
        print("❌ No clear disease detected from those symptoms.")
        print("💡 Try describing more symptoms. Examples:")
        print("   • 'thirst, dark urine, dry mouth' → Dehydration")
        print("   • 'fatigue, pale skin, weakness'  → Anemia")
        print("   • 'frequent urination, hunger'    → Diabetes")
        print("   • 'headache, dizziness, chest pain' → Hypertension")
        continue

    for i, (d, s) in enumerate(filtered):
        conf = "🟢 High" if s >= 6 else "🟡 Medium" if s >= 3 else "🔴 Low"
        label = "🔵 PRIMARY" if i == 0 else "🟠 ALTERNATIVE"

        print(f"\n{label}: {d}")
        print(f"  Confidence : {conf}")
        print(f"  Score      : {round(s, 2)}")
        print(f"  Matched    : {', '.join(matched[d])}")
        print(f"  Probability: {probs[d]}%")

    # Probability breakdown
    print("\n📊 Full Probability Breakdown:")
    for d, p in sorted(probs.items(), key=lambda x: x[1], reverse=True):
        bar = "█" * int(p / 10) + "░" * (10 - int(p / 10))
        print(f"  {d:<15} {bar} {p}%")

    # Next step
    print(f"\n--- NEXT STEP ---")
    top_disease = filtered[0][0]
    print(next_steps.get(top_disease, "👉 Consult a doctor"))

    # Triage
    print(f"\n--- TRIAGE ---")
    print(triage(query))

    # Follow-up
    fq = follow_up(top_disease, matched[top_disease])
    if fq:
        print(f"\n🤖 Follow-up question: {fq}")

    print("=" * 50)
    print("⚠️  Disclaimer: This is for educational use only. Consult a doctor.")