import streamlit as st
import math
import os
import re
import json
import uuid
from datetime import datetime
from dotenv import load_dotenv

# ═══════════════════════════════════════════════════════
# SAFE IMPORTS
# ═══════════════════════════════════════════════════════
try:
    import speech_recognition as sr
    VOICE_ENABLED = True
except ImportError:
    VOICE_ENABLED = False

load_dotenv()
API_KEY = os.getenv("OPENAI_API_KEY")

# ═══════════════════════════════════════════════════════
# PATIENT STORAGE
# ═══════════════════════════════════════════════════════
PATIENTS_FILE = "patients.json"

def load_patients():
    if os.path.exists(PATIENTS_FILE):
        with open(PATIENTS_FILE, "r") as f:
            return json.load(f)
    return {}

def save_patients(data):
    with open(PATIENTS_FILE, "w") as f:
        json.dump(data, f, indent=2)

def get_patient(pid):
    return load_patients().get(pid)

def upsert_patient(pid, record):
    data = load_patients()
    data[pid] = record
    save_patients(data)

def delete_patient(pid):
    data = load_patients()
    if pid in data:
        del data[pid]
        save_patients(data)

# ═══════════════════════════════════════════════════════
# KNOWLEDGE BASE
# ═══════════════════════════════════════════════════════

disease_map = {
    "Diabetes":     ["frequent urination", "thirst", "weight loss", "blurred vision", "hunger", "fatigue"],
    "Anemia":       ["fatigue", "pale skin", "dizziness", "weakness", "shortness of breath"],
    "Dehydration":  ["dry mouth", "thirst", "dark urine", "fatigue", "dizziness", "low urine output"],
    "Hypertension": ["headache", "blurred vision", "chest pain", "dizziness", "nausea"]
}

critical_map = {
    "Diabetes":     ["frequent urination", "weight loss"],
    "Anemia":       ["pale skin", "shortness of breath"],
    "Dehydration":  ["dark urine", "dry mouth"],
    "Hypertension": ["chest pain", "headache"]
}

next_step_map = {
    "Diabetes":     "HbA1c test + Fasting blood glucose + Kidney function test",
    "Anemia":       "CBC (Complete Blood Count) + Hemoglobin test",
    "Dehydration":  "Drink ORS / fluids immediately; electrolytes if severe",
    "Hypertension": "Check BP (target < 120/80 mmHg); ECG if chest pain"
}

question_bank = [
    {"id":"onset",      "question":"How long have you had these symptoms? (hours / days / weeks)","probes":[],"phase":"onset","priority":10},
    {"id":"urination",  "question":"Are you urinating more than usual, especially at night?","probes":["frequent urination"],"targets":["Diabetes"],"phase":"probe","priority":9},
    {"id":"skin_color", "question":"Have you or others noticed your skin looking paler than normal?","probes":["pale skin"],"targets":["Anemia"],"phase":"probe","priority":9},
    {"id":"urine_color","question":"What color is your urine — darker than usual (dark yellow or brown)?","probes":["dark urine"],"targets":["Dehydration"],"phase":"probe","priority":9},
    {"id":"bp_history", "question":"Do you or your family have a history of high blood pressure?","probes":["headache"],"targets":["Hypertension"],"phase":"probe","priority":9},
    {"id":"weight",     "question":"Have you lost weight recently without trying?","probes":["weight loss"],"targets":["Diabetes"],"phase":"probe","priority":8},
    {"id":"breathless", "question":"Do you get short of breath climbing stairs or doing light activity?","probes":["shortness of breath"],"targets":["Anemia"],"phase":"probe","priority":8},
    {"id":"fluids",     "question":"How much water have you had in the last 12 hours?","probes":["dry mouth","thirst"],"targets":["Dehydration"],"phase":"probe","priority":8},
    {"id":"chest",      "question":"Any chest pain, tightness, or pounding heartbeat?","probes":["chest pain"],"targets":["Hypertension"],"phase":"probe","priority":10},
    {"id":"vision",     "question":"Is your vision blurry or have you had recent vision changes?","probes":["blurred vision"],"targets":["Diabetes","Hypertension"],"phase":"probe","priority":7},
    {"id":"weakness",   "question":"Do you feel general weakness or difficulty with daily tasks?","probes":["weakness"],"targets":["Anemia"],"phase":"probe","priority":7},
    {"id":"severity",   "question":"On a scale of 1–10, how severe are your symptoms?","probes":[],"phase":"severity","priority":6},
    {"id":"history",    "question":"Do you have existing medical conditions or take any medications?","probes":[],"phase":"history","priority":5},
]

BASE_MAX_PROBE_QUESTIONS = 4
MIN_SYMPTOMS_DIAGNOSE    = 2

# ═══════════════════════════════════════════════════════
# NORMALIZATION
# ═══════════════════════════════════════════════════════

synonyms = {
    "peeing a lot":"frequent urination","urinating often":"frequent urination",
    "very thirsty":"thirst","tired":"fatigue","no energy":"fatigue","exhausted":"fatigue",
    "giddiness":"dizziness","lightheaded":"dizziness","pale":"pale skin",
    "dark pee":"dark urine","mouth dry":"dry mouth","losing weight":"weight loss",
    "cant breathe":"shortness of breath","short of breath":"shortness of breath",
    "headaches":"headache","blurry vision":"blurred vision","weak":"weakness",
    "hungry":"hunger","no appetite":"hunger",
}
phrases = [
    "frequent urination","dry mouth","dark urine","low urine output",
    "shortness of breath","chest pain","blurred vision","pale skin","weight loss"
]

def normalize(text):
    text = re.sub(r"[^\w\s]", " ", text.lower().strip())
    for k, v in synonyms.items():
        text = text.replace(k, v)
    for p in phrases:
        if p in text:
            text += " " + p
    return text

# ═══════════════════════════════════════════════════════
# IDF ENGINE
# ═══════════════════════════════════════════════════════

symptom_freq = {}
for syms in disease_map.values():
    for s in syms:
        symptom_freq[s] = symptom_freq.get(s, 0) + 1

def idf(symptom):
    return round(math.log(len(disease_map) / symptom_freq.get(symptom, 1)) + 1, 3)

# ═══════════════════════════════════════════════════════
# DOCTOR INTELLIGENCE LAYER — TIME / SEVERITY / AGE
# ═══════════════════════════════════════════════════════

def extract_duration(context):
    """Detect acute vs chronic from context"""
    ctx = context.lower()
    if any(w in ctx for w in ["hour","hours","today","morning","since morning"]):
        return "acute"
    if any(w in ctx for w in ["week","weeks","month","months","year","years","long time"]):
        return "chronic"
    if "day" in ctx or "days" in ctx:
        # check if few days (acute) or many days
        nums = re.findall(r'\b(\d+)\s*day', ctx)
        if nums and int(nums[0]) <= 3:
            return "acute"
        return "subacute"
    return "unknown"

def extract_severity(context):
    """Extract numeric severity (1-10) from context"""
    nums = re.findall(r'\b([1-9]|10)\b', context)
    if nums:
        return max(int(n) for n in nums)
    return None

def adjust_scores(scores, context, patient_age=None):
    """
    Time-aware + severity-aware + age-aware score adjustment.
    This is the 10/10 intelligence layer.
    """
    duration = extract_duration(context)
    severity = extract_severity(context)
    adjusted = {k: v for k, v in scores.items()}

    for disease in adjusted:

        # ── TIME LOGIC ──────────────────────────────────
        if duration == "acute":
            if disease == "Dehydration":
                adjusted[disease] *= 1.35   # short onset → dehydration more likely
            if disease == "Diabetes":
                adjusted[disease] *= 0.80   # diabetes is chronic; acute → less likely

        elif duration == "chronic":
            if disease == "Diabetes":
                adjusted[disease] *= 1.30   # weeks/months → diabetes boost
            if disease == "Anemia":
                adjusted[disease] *= 1.20   # anemia develops slowly
            if disease == "Dehydration":
                adjusted[disease] *= 0.75   # dehydration unlikely to last weeks

        elif duration == "subacute":
            # 4-7 days: slight boosts
            if disease == "Hypertension":
                adjusted[disease] *= 1.10

        # ── SEVERITY LOGIC ──────────────────────────────
        if severity is not None:
            if severity >= 8:
                if disease == "Hypertension":
                    adjusted[disease] *= 1.25
                if disease == "Anemia":
                    adjusted[disease] *= 1.15
            elif severity <= 3:
                # Mild → less likely to be serious
                if disease == "Hypertension":
                    adjusted[disease] *= 0.85

        # ── AGE RISK ────────────────────────────────────
        if patient_age:
            if patient_age > 40:
                if disease == "Hypertension":
                    adjusted[disease] *= 1.25
                if disease == "Diabetes":
                    adjusted[disease] *= 1.15
            if patient_age < 25:
                if disease == "Hypertension":
                    adjusted[disease] *= 0.80
                if disease == "Dehydration":
                    adjusted[disease] *= 1.10

    return adjusted

# ═══════════════════════════════════════════════════════
# DIAGNOSIS ENGINE
# ═══════════════════════════════════════════════════════

def diagnose(full_context, current_query, patient_age=None):
    tokens_ctx = set(full_context.split())
    tokens_cur = set(current_query.split())
    scores = {}; matches = {}

    for disease, symptoms in disease_map.items():
        score = 0.0; matched = []
        for s in symptoms:
            w = idf(s)
            def sm(text, tokens, _s=s):
                return _s in text or any(word in tokens for word in _s.split())
            if sm(current_query, tokens_cur):
                score += 3.0 * w; matched.append(s)
            elif sm(full_context, tokens_ctx):
                score += 1.5 * w
        for c in critical_map[disease]:
            if c in full_context:
                score += 2.0
        scores[disease]  = (score + 1.0) ** 1.2
        matches[disease] = matched

    # ── APPLY 10/10 INTELLIGENCE LAYER ──────────────────
    scores = adjust_scores(scores, full_context, patient_age)

    total = sum(scores.values())
    probs = {d: round((scores[d]/total)*100, 1) for d in scores} if total else {d: 0.0 for d in scores}
    sorted_d = sorted(scores.items(), key=lambda x: x[1], reverse=True)

    if any(len(matches[d]) > 0 for d in matches):
        top = [(d, s) for d, s in sorted_d if len(matches[d]) > 0][:2]
    else:
        top = sorted_d[:2]

    return top, matches, probs, scores

def confidence_label(probs, primary):
    """
    Realistic confidence — doctors never say 'High' without tests.
    """
    p = probs.get(primary, 0)
    if p > 75:
        return "🟡 Moderate–High (Lab confirmation needed)"
    elif p > 55:
        return "🟡 Moderate suspicion"
    elif p > 35:
        return "🟠 Low–Moderate (Further evaluation required)"
    else:
        return "🔴 Low confidence (Broad differential)"

def is_ambiguous(probs, top):
    if len(top) < 2:
        return False
    diff = abs(probs[top[0][0]] - probs[top[1][0]])
    return diff < 20

# ═══════════════════════════════════════════════════════
# QUESTION STRATEGY ENGINE
# ═══════════════════════════════════════════════════════

def get_next_question(asked_ids, full_context, top_diseases):
    known_symptoms = {s for d in disease_map for s in disease_map[d] if s in full_context}
    top_names      = [d for d, _ in top_diseases] if top_diseases else list(disease_map.keys())
    candidates     = []

    for q in question_bank:
        if q["id"] in asked_ids:
            continue
        probes = q.get("probes", [])
        if probes and any(p in known_symptoms for p in probes):
            continue
        score   = q["priority"]
        targets = q.get("targets", [])
        if any(t in top_names for t in targets):
            score += 5

        if len(top_diseases) >= 2:
            from_top1 = any(t == top_diseases[0][0] for t in targets)
            from_top2 = any(t == top_diseases[1][0] for t in targets)
            if from_top1 and not from_top2:
                score += 3

        if q["phase"] == "onset" and "onset" not in asked_ids:
            score += 20
        if q["id"] == "chest" and "chest pain" not in full_context:
            score += 10
        candidates.append((score, q))

    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1]

def count_known_symptoms(full_context):
    return sum(1 for syms in disease_map.values() for s in syms if s in full_context)

# ═══════════════════════════════════════════════════════
# RISK METER
# ═══════════════════════════════════════════════════════

def compute_risk_score(ctx):
    risk_factors = {
        "chest pain": 5,
        "shortness of breath": 4,
        "fainting": 5,
        "unconscious": 5,
        "confusion": 4,
        "dizziness": 2,
        "dark urine": 2,
        "pale skin": 2,
        "blurred vision": 2,
        "headache": 2,
        "frequent urination": 1,
        "fatigue": 1,
    }
    risk = sum(w for s, w in risk_factors.items() if s in ctx)
    return min(risk, 10)

def render_risk_meter(ctx):
    score = compute_risk_score(ctx)
    level = "HIGH" if score >= 6 else "MEDIUM" if score >= 3 else "LOW"
    label = "🚨 HIGH RISK" if level == "HIGH" else "⚠️ MEDIUM RISK" if level == "MEDIUM" else "✅ LOW RISK"
    st.markdown(f"**Risk Meter:** {label}")
    st.progress(score / 10)
    if level == "HIGH":
        st.error("⚠️ Urgent symptoms detected. Please seek immediate medical attention.")

# ═══════════════════════════════════════════════════════
# TRIAGE + AI INSIGHT
# ═══════════════════════════════════════════════════════

def triage(query):
    urgent = ["chest pain", "shortness of breath", "fainting", "unconscious", "confusion"]
    if any(k in query for k in urgent):
        return "🚨 URGENT — Seek immediate medical attention"
    return "🟢 Non-urgent — Schedule a doctor visit soon"

def ai_reason(disease, symptoms):
    if len(symptoms) >= 3:
        return f"Pattern of {', '.join(symptoms)} is classically associated with {disease}."
    try:
        if not API_KEY or not symptoms:
            return f"{disease} suspected based on: {', '.join(symptoms) if symptoms else 'reported symptoms'}."
        from openai import OpenAI
        client = OpenAI(api_key=API_KEY)
        res = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role":"user","content":f"In 1-2 sentences explain why [{', '.join(symptoms)}] suggests {disease}."}],
            max_tokens=60
        )
        return res.choices[0].message.content
    except Exception:
        return f"{disease} suspected based on: {', '.join(symptoms)}."

@st.cache_data(show_spinner=False)
def ai_reason_cached(disease, symptoms_tuple):
    return ai_reason(disease, list(symptoms_tuple))

# ═══════════════════════════════════════════════════════
# DIAGNOSIS REPORT BUILDER — 10/10 VERSION
# ═══════════════════════════════════════════════════════

def build_diagnosis_reply(top, matches, probs, scores, full_context, mode="doctor"):
    primary, p_score = top[0]
    all_matched = [s for s in disease_map[primary] if s in full_context]
    conf        = confidence_label(probs, primary)
    duration    = extract_duration(full_context)
    severity    = extract_severity(full_context)

    if mode == "patient":
        reply  = "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
        reply += "🩺 What I Think You Might Have\n"
        reply += "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\n"
        reply += f"It looks like you might have **{primary}**.\n"
        reply += f"Your matching symptoms: {', '.join(all_matched) if all_matched else 'as you described'}.\n\n"

        if len(top) > 1:
            reply += f"There's also a smaller chance it could be **{top[1][0]}** ({probs[top[1][0]]}%).\n\n"

        # Time context in simple language
        if duration == "acute":
            reply += "⏱️ Since your symptoms started recently, it could also be dehydration.\n\n"
        elif duration == "chronic":
            reply += "📅 Since your symptoms have lasted a while, this needs proper evaluation.\n\n"

        reply += f"📌 What to do next:\n   {next_step_map.get(primary, 'See a doctor soon')}\n"
        reply += f"\n{triage(full_context)}\n"
        reply += "\n⚠️ Note: Symptoms can overlap between conditions. Lab tests are needed to confirm.\n"
        reply += "\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
        reply += "⚠️ Please consult a real doctor for final diagnosis."
        return reply

    # ── DOCTOR MODE: Full clinical output ──────────────
    reply  = "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
    reply += "🩺 CLINICAL ASSESSMENT\n"
    reply += "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\n"

    reply += f"🧠 Primary Diagnosis   : {primary}\n"
    reply += f"   Confidence          : {conf}\n"
    reply += f"   Supporting Symptoms : {', '.join(all_matched) if all_matched else 'None confirmed'}\n"

    # Duration & severity context
    dur_str = {"acute": "Acute (< 3 days)", "subacute": "Subacute (few days)", "chronic": "Chronic (weeks+)", "unknown": "Unknown"}.get(duration, "Unknown")
    reply += f"   Duration Profile    : {dur_str}\n"
    if severity:
        reply += f"   Reported Severity   : {severity}/10\n"

    if len(top) > 1:
        alt, _ = top[1]
        reply += f"\n⚠️  Differential Dx    : {alt} ({probs[alt]}%)\n"

    # Probability breakdown with thicker bars
    reply += "\n📊 Probability Breakdown:\n"
    for d, p in sorted(probs.items(), key=lambda x: x[1], reverse=True):
        filled = int(p / 5)
        bar    = "█" * filled + "░" * (20 - filled)
        reply += f"  {d:<15} {bar} {p}%\n"

    # Clinical insight
    insight = ai_reason_cached(primary, tuple(all_matched))
    reply  += f"\n💡 Clinical Insight:\n   {insight}\n"

    # ── UNCERTAINTY NOTE (10/10 differentiator) ────────
    reply += "\n⚠️  Medical Note:\n"
    reply += "   Symptom overlap exists between similar conditions.\n"
    reply += "   Probability scores are indicative — NOT diagnostic.\n"
    reply += "   Lab confirmation is required before any treatment decision.\n"

    # Time-based clinical note
    if duration == "acute":
        reply += "\n🕒 Temporal Note: Acute onset (< 3 days) — Dehydration and acute infections are higher priority differentials.\n"
    elif duration == "chronic":
        reply += "\n🕒 Temporal Note: Chronic presentation — Metabolic and systemic conditions (e.g., Diabetes, Anemia) are more clinically significant.\n"

    # Differential reasoning
    reply += "\n🔍 Differential Reasoning:\n"
    for d in disease_map:
        if d == primary:
            continue
        missing = [s for s in critical_map[d] if s not in full_context]
        if missing:
            reply += f"  • {d}: key signs absent — {', '.join(missing)}\n"
        else:
            reply += f"  • {d}: cannot be fully excluded without testing\n"

    reply += f"\n📌 Recommended Tests:\n   {next_step_map.get(primary, 'Consult a doctor')}\n"
    reply += f"\n{triage(full_context)}\n"
    reply += "\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
    reply += "⚠️ AI-assisted clinical assessment only. Qualified doctor consultation required."
    return reply

# ═══════════════════════════════════════════════════════
# DOWNLOAD REPORT
# ═══════════════════════════════════════════════════════

def generate_report(rec, visit):
    lines = [
        "=" * 50,
        "        DOCTOR AI — PATIENT REPORT",
        "=" * 50,
        f"Name   : {rec['name']}",
        f"Age    : {rec['age']}",
        f"Gender : {rec['gender']}",
        f"Visit  : {visit['date']}",
        f"Diag.  : {visit.get('diagnosis', 'Pending')}",
        "",
        "--- CONVERSATION ---",
    ]
    for role, msg in visit["chat"]:
        prefix = "Patient:" if role == "user" else "AI Doctor:"
        lines.append(f"{prefix} {msg}")
    lines += ["", "⚠️ For educational use only. Consult a qualified doctor."]
    return "\n".join(lines)

# ═══════════════════════════════════════════════════════
# VOICE INPUT
# ═══════════════════════════════════════════════════════

def get_voice_input():
    if not VOICE_ENABLED:
        st.warning("🎙️ Voice feature not available. Run: pip install SpeechRecognition pyaudio")
        return ""
    try:
        r = sr.Recognizer()
        with sr.Microphone() as source:
            st.info("🎙️ Listening... speak now")
            r.adjust_for_ambient_noise(source, duration=0.5)
            audio = r.listen(source, timeout=5, phrase_time_limit=10)
        text = r.recognize_google(audio)
        return text
    except sr.WaitTimeoutError:
        st.warning("⏱️ No speech detected. Please try again.")
        return ""
    except sr.UnknownValueError:
        st.warning("🔇 Could not understand. Please try again.")
        return ""
    except Exception as e:
        st.warning(f"🎙️ Voice not available: {str(e)}")
        return ""

# ═══════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════

def new_patient_record(name, age, gender):
    return {
        "id":         str(uuid.uuid4())[:8],
        "name":       name.strip().title(),
        "age":        age,
        "gender":     gender,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "visits":     []
    }

def new_visit():
    return {
        "visit_id":      str(uuid.uuid4())[:6],
        "date":          datetime.now().strftime("%Y-%m-%d %H:%M"),
        "chat":          [],
        "context":       "",
        "phase":         "greeting",
        "asked_ids":     [],
        "probe_count":   0,
        "top_diseases":  [],
        "last_q_probes": [],
        "diagnosis":     None
    }

def current_visit(record):
    if not record["visits"]:
        v = new_visit()
        record["visits"].append(v)
    return record["visits"][-1]

# ═══════════════════════════════════════════════════════
# UI STYLES
# ═══════════════════════════════════════════════════════

st.set_page_config(page_title="Doctor AI", page_icon="🏥", layout="wide")

st.markdown("""
<style>
    [data-testid="stSidebar"] { background: #0d1117; border-right: 1px solid #21262d; }
    .patient-card {
        background: #161b22; border: 1px solid #30363d;
        border-radius: 10px; padding: 10px 14px;
        margin-bottom: 8px; cursor: pointer;
    }
    .patient-card:hover { border-color: #58a6ff; }
    .patient-card.active { border-color: #3fb950; background: #0d2818; }
    .chat-user {
        background: #1a3a5c; padding: 9px 14px;
        border-radius: 12px 12px 2px 12px;
        margin: 5px 0 5px auto; color: #90cdf4;
        font-size: 0.92rem; max-width: 82%;
    }
    .chat-bot {
        background: #1c2a1c; padding: 9px 14px;
        border-radius: 12px 12px 12px 2px;
        margin: 5px auto 5px 0; color: #9ae6b4;
        white-space: pre-wrap; font-size: 0.88rem;
        font-family: monospace; max-width: 90%;
    }
    .chat-question {
        background: #2a2a0d; padding: 9px 14px;
        border-radius: 12px 12px 12px 2px;
        margin: 5px auto 5px 0; color: #f6e05e;
        font-size: 0.92rem; max-width: 90%;
        border-left: 3px solid #d69e2e;
    }
    .disclaimer {
        background: #2d1515; border-left: 4px solid #e53e3e;
        padding: 7px 12px; border-radius: 6px;
        font-size: 0.78rem; color: #fc8181; margin-bottom: 12px;
    }
    .badge {
        display:inline-block; padding: 2px 8px;
        border-radius: 10px; font-size: 0.7rem;
        background: #2d3748; color: #a0aec0; margin-right: 4px;
    }
    .mode-badge-doctor {
        display:inline-block; padding: 3px 10px;
        border-radius: 12px; font-size: 0.75rem;
        background: #1a3a5c; color: #90cdf4;
        border: 1px solid #3182ce; margin-left: 8px;
    }
    .mode-badge-patient {
        display:inline-block; padding: 3px 10px;
        border-radius: 12px; font-size: 0.75rem;
        background: #1c2a1c; color: #9ae6b4;
        border: 1px solid #38a169; margin-left: 8px;
    }
    .timeline-item {
        border-left: 2px solid #30363d;
        padding-left: 12px; margin-bottom: 8px;
    }
</style>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════
# SESSION STATE
# ═══════════════════════════════════════════════════════

if "active_pid" not in st.session_state:
    st.session_state.active_pid = None
    st.session_state.ui_mode    = "home"

if "view_mode" not in st.session_state:
    st.session_state.view_mode = "doctor"

# ═══════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("## 🏥 Doctor AI")
    st.markdown("---")

    st.markdown("### 👁️ View Mode")
    mode_col1, mode_col2 = st.columns(2)
    with mode_col1:
        if st.button("👨‍⚕️ Doctor", use_container_width=True,
                     type="primary" if st.session_state.view_mode == "doctor" else "secondary"):
            st.session_state.view_mode = "doctor"
            st.rerun()
    with mode_col2:
        if st.button("🧑 Patient", use_container_width=True,
                     type="primary" if st.session_state.view_mode == "patient" else "secondary"):
            st.session_state.view_mode = "patient"
            st.rerun()

    if st.session_state.view_mode == "doctor":
        st.caption("Full probabilities + clinical logic")
    else:
        st.caption("Simple explanations for patients")

    st.markdown("---")

    if st.button("➕ New Patient", use_container_width=True):
        st.session_state.ui_mode = "new_patient"
        st.rerun()

    if st.button("📊 Analytics", use_container_width=True):
        st.session_state.ui_mode = "analytics"
        st.rerun()

    st.markdown("### 👥 Patients")
    patients = load_patients()
    if not patients:
        st.caption("No patients yet. Add one above.")
    else:
        for pid, rec in sorted(patients.items(), key=lambda x: x[1]["created_at"], reverse=True):
            is_active  = st.session_state.active_pid == pid
            last_visit = rec["visits"][-1]["date"] if rec["visits"] else "No visits"
            dx         = rec["visits"][-1].get("diagnosis") if rec["visits"] else None
            dx_str     = f" • {dx}" if dx else ""
            label = f"{'🟢 ' if is_active else ''}{rec['name']} ({rec['age']}{rec['gender'][0]}){dx_str}\n📅 {last_visit}"
            if st.button(label, key=f"btn_{pid}", use_container_width=True):
                st.session_state.active_pid = pid
                st.session_state.ui_mode    = "chat"
                st.rerun()

    st.markdown("---")
    st.markdown("### 📊 Stats")
    total    = len(patients)
    dx_count = sum(1 for r in patients.values() if r["visits"] and r["visits"][-1].get("diagnosis"))
    st.metric("Total Patients", total)
    st.metric("Diagnosed",      dx_count)

# ═══════════════════════════════════════════════════════
# MAIN — NEW PATIENT
# ═══════════════════════════════════════════════════════

if st.session_state.ui_mode == "new_patient":
    st.markdown("## ➕ Register New Patient")
    st.markdown("---")

    c1, c2, c3 = st.columns([3, 1, 1])
    with c1:
        name   = st.text_input("Full Name *", placeholder="e.g. Ravi Kumar")
    with c2:
        age    = st.number_input("Age *", min_value=1, max_value=120, value=30)
    with c3:
        gender = st.selectbox("Gender *", ["Male", "Female", "Other"])

    col_save, col_cancel = st.columns([1, 3])
    with col_save:
        if st.button("✅ Register & Start", use_container_width=True):
            if name.strip():
                rec = new_patient_record(name, age, gender)
                v = new_visit()
                v["chat"].append(("bot_question",
                    f"Hello {rec['name']}! I'm your AI clinical assistant. 🩺\n\n"
                    "Please tell me your main symptoms — what has been bothering you?"
                ))
                rec["visits"].append(v)
                upsert_patient(rec["id"], rec)
                st.session_state.active_pid = rec["id"]
                st.session_state.ui_mode    = "chat"
                st.rerun()
            else:
                st.error("Please enter patient name.")
    with col_cancel:
        if st.button("Cancel"):
            st.session_state.ui_mode = "home"
            st.rerun()

# ═══════════════════════════════════════════════════════
# MAIN — HOME
# ═══════════════════════════════════════════════════════

elif st.session_state.ui_mode == "home":
    st.markdown("## 🏥 Doctor AI — Clinical Decision Support System")
    st.markdown("""
    <div class="disclaimer">
    ⚠️ <strong>Disclaimer:</strong> Educational use only. NOT a substitute for professional medical advice.
    </div>""", unsafe_allow_html=True)

    st.markdown("""
    ### How to use:
    1. Click **➕ New Patient** in the sidebar to register
    2. Answer the AI doctor's questions
    3. Get a diagnosis with probability breakdown
    4. Return anytime — patient history is saved 📁
    5. Add multiple patients and switch between them
    6. Use **👁️ View Mode** to switch between Doctor and Patient views
    """)

    patients = load_patients()
    if patients:
        st.markdown("---")
        st.markdown("### 📋 Recent Patients")
        cols = st.columns(3)
        for i, (pid, rec) in enumerate(list(patients.items())[:6]):
            with cols[i % 3]:
                dx       = rec["visits"][-1].get("diagnosis") if rec["visits"] else "Pending"
                visits_n = len(rec["visits"])
                st.markdown(f"""
                <div class="patient-card">
                <strong>{rec['name']}</strong> &nbsp;
                <span class="badge">{rec['age']} {rec['gender'][0]}</span>
                <span class="badge">{visits_n} visit(s)</span><br>
                <small style="color:#8b949e">📅 {rec['created_at']}</small><br>
                <small style="color:#3fb950">🩺 {dx or 'No diagnosis yet'}</small>
                </div>
                """, unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════
# MAIN — ANALYTICS DASHBOARD
# ═══════════════════════════════════════════════════════

elif st.session_state.ui_mode == "analytics":
    st.markdown("## 📊 Patient Analytics Dashboard")
    st.markdown("---")

    if st.button("← Back"):
        st.session_state.ui_mode = "home"
        st.rerun()

    patients = load_patients()

    if not patients:
        st.info("No patient data yet.")
    else:
        total         = len(patients)
        all_diagnoses = []
        total_visits  = 0

        for rec in patients.values():
            total_visits += len(rec["visits"])
            for v in rec["visits"]:
                if v.get("diagnosis"):
                    all_diagnoses.append(v["diagnosis"])

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("👥 Total Patients",      total)
        col2.metric("🏥 Total Visits",        total_visits)
        col3.metric("🩺 Diagnosed",           len(all_diagnoses))
        col4.metric("📈 Avg Visits/Patient",  round(total_visits / total, 1) if total else 0)

        st.markdown("---")
        st.markdown("### 🧬 Diagnosis Distribution")
        if all_diagnoses:
            dist = {}
            for d in all_diagnoses:
                dist[d] = dist.get(d, 0) + 1
            for disease, count in sorted(dist.items(), key=lambda x: x[1], reverse=True):
                pct = round(count / len(all_diagnoses) * 100)
                st.markdown(f"`{disease:<15}` {count} patients ({pct}%)")
                st.progress(pct / 100)
        else:
            st.info("No diagnoses recorded yet.")

        st.markdown("---")
        st.markdown("### 🧬 Patient Timelines")
        for pid, rec in patients.items():
            if not rec["visits"]:
                continue
            with st.expander(f"📋 {rec['name']} ({len(rec['visits'])} visits)"):
                for i, v in enumerate(rec["visits"]):
                    dx    = v.get("diagnosis") or "In progress"
                    color = "#3fb950" if v.get("diagnosis") else "#8b949e"
                    st.markdown(
                        f"<div class='timeline-item'>"
                        f"<span style='color:{color}'>●</span> "
                        f"<strong>Visit {i+1}</strong> — {v['date']} → "
                        f"<span style='color:{color}'>{dx}</span>"
                        f"</div>",
                        unsafe_allow_html=True
                    )

# ═══════════════════════════════════════════════════════
# MAIN — CHAT VIEW
# ═══════════════════════════════════════════════════════

elif st.session_state.ui_mode == "chat" and st.session_state.active_pid:
    pid      = st.session_state.active_pid
    patients = load_patients()

    if pid not in patients:
        st.error("Patient not found.")
        st.session_state.ui_mode = "home"
        st.rerun()

    rec   = patients[pid]
    visit = current_visit(rec)

    mode_badge = (
        "<span class='mode-badge-doctor'>👨‍⚕️ Doctor Mode</span>"
        if st.session_state.view_mode == "doctor"
        else "<span class='mode-badge-patient'>🧑 Patient Mode</span>"
    )

    col_h1, col_h2, col_h3, col_h4 = st.columns([4, 1, 1, 1])
    with col_h1:
        st.markdown(
            f"### 🩺 {rec['name']} &nbsp;"
            f"<span class='badge'>{rec['age']} yrs</span> "
            f"<span class='badge'>{rec['gender']}</span> "
            f"<span class='badge'>{len(rec['visits'])} visit(s)</span>"
            f"{mode_badge}",
            unsafe_allow_html=True
        )
    with col_h2:
        if st.button("📋 History"):
            st.session_state.ui_mode = "history"
            st.rerun()
    with col_h3:
        if st.button("🔁 New Visit"):
            v = new_visit()
            v["chat"].append(("bot_question",
                f"Welcome back, {rec['name']}! 🩺\n\n"
                "What symptoms are you experiencing today?"
            ))
            rec["visits"].append(v)
            upsert_patient(pid, rec)
            st.rerun()
    with col_h4:
        if st.button("🗑️ Delete"):
            delete_patient(pid)
            st.session_state.active_pid = None
            st.session_state.ui_mode    = "home"
            st.rerun()

    st.markdown("""
    <div class="disclaimer">
    ⚠️ Educational use only. Always consult a qualified doctor.
    </div>""", unsafe_allow_html=True)

    if visit["context"].strip():
        render_risk_meter(visit["context"])

    phase_labels = {
        "greeting": "🟡 Chief complaint",
        "probing":  f"🔵 History taking ({visit.get('probe_count',0)}/{BASE_MAX_PROBE_QUESTIONS})",
        "done":     "✅ Assessment complete"
    }
    st.markdown(
        f'<span class="badge" style="background:#1c2333;color:#8b949e">'
        f'Visit: {visit["date"]}</span> '
        f'<span class="badge" style="background:#1c2333;color:#8b949e">'
        f'{phase_labels.get(visit["phase"],"")}</span>',
        unsafe_allow_html=True
    )
    st.markdown("---")

    # Chat display
    chat_container = st.container()
    with chat_container:
        for role, msg in visit["chat"]:
            if role == "user":
                st.markdown(f'<div class="chat-user">🧑 {msg}</div>', unsafe_allow_html=True)
            elif role == "bot_question":
                st.markdown(f'<div class="chat-question">🩺 {msg}</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="chat-bot">📋 {msg}</div>', unsafe_allow_html=True)

    # Input area
    if visit["phase"] != "done":
        col_i, col_v, col_b = st.columns([5, 1, 1])

        if st.session_state.get("_clear_input"):
            st.session_state["chat_input"] = ""
            st.session_state["_clear_input"] = False

        if st.session_state.get("_voice_text"):
            st.session_state["chat_input"] = st.session_state["_voice_text"]
            st.session_state["_voice_text"] = ""

        with col_i:
            user_input = st.text_input(
                "reply", key="chat_input",
                label_visibility="collapsed",
                placeholder="Type symptoms or use 🎙️ voice..."
            )
        with col_v:
            if st.button("🎙️", help="Speak your symptoms", use_container_width=True):
                voice_text = get_voice_input()
                if voice_text:
                    st.session_state["_voice_text"] = voice_text
                    st.rerun()
        with col_b:
            send = st.button("Send", use_container_width=True)

        # ── PROCESS INPUT ──────────────────────────────────
        if send and user_input.strip():
            q = normalize(user_input)
            visit["chat"].append(("user", user_input))

            yes_words  = {"yes","yeah","yep","correct","i do","i have","definitely"}
            no_words   = {"no","nope","nah","not really","i dont","i don't","never"}
            user_lower = user_input.lower().strip()
            last_probes = visit.get("last_q_probes", [])

            # YES/NO handling — deduplicated
            if any(w in user_lower for w in yes_words) and last_probes:
                for probe in last_probes:
                    if probe not in visit["context"]:
                        visit["context"] += " " + probe
            elif any(w in user_lower for w in no_words) and last_probes:
                for probe in last_probes:
                    tag = "no_" + probe.replace(" ", "_")
                    if tag not in visit["context"]:
                        visit["context"] += " " + tag

            # Deduplicated context update
            for word in q.split():
                if word not in visit["context"]:
                    visit["context"] += " " + word

            full_context = visit["context"].strip()
            phase        = visit["phase"]

            # ── Determine dynamic max probe questions ──────
            top_for_check, _, probs_for_check, _ = diagnose(full_context, q, rec["age"])
            ambiguous_now = is_ambiguous(probs_for_check, top_for_check)
            max_probes    = BASE_MAX_PROBE_QUESTIONS + (2 if ambiguous_now else 0)

            def ask_next(lead=""):
                nq = get_next_question(visit["asked_ids"], full_context, visit["top_diseases"])
                if nq:
                    visit["asked_ids"].append(nq["id"])
                    visit["probe_count"] = visit.get("probe_count", 0) + 1
                    visit["last_q_probes"] = nq.get("probes", [])
                    visit["chat"].append(("bot_question", (lead + "\n\n" if lead else "") + nq["question"]))
                    return True
                return False

            if phase == "greeting":
                visit["phase"] = "probing"
                top, matches, probs, scores = diagnose(full_context, q, rec["age"])
                visit["top_diseases"] = top

                urgent = any(k in full_context for k in ["chest pain","shortness of breath","fainting","unconscious"])
                if urgent:
                    reply = build_diagnosis_reply(top, matches, probs, scores, full_context, st.session_state.view_mode)
                    visit["chat"].append(("bot", reply))
                    visit["diagnosis"] = top[0][0] if top else None
                    visit["phase"] = "done"
                else:
                    sym_summary = ", ".join(matches[top[0][0]]) if top else "your symptoms"
                    ack = f"I see — you're experiencing {sym_summary}. Let me ask a few focused questions."
                    if not ask_next(ack):
                        reply = build_diagnosis_reply(top, matches, probs, scores, full_context, st.session_state.view_mode)
                        visit["chat"].append(("bot", reply))
                        visit["diagnosis"] = top[0][0] if top else None
                        visit["phase"] = "done"

            elif phase == "probing":
                top, matches, probs, scores = diagnose(full_context, q, rec["age"])
                visit["top_diseases"] = top

                known_count    = count_known_symptoms(full_context)
                probe_count    = visit.get("probe_count", 0)
                top_confidence = scores[top[0][0]] if top else 0
                ambiguous      = is_ambiguous(probs, top)

                should_diagnose = (
                    probe_count >= max_probes
                    or known_count >= MIN_SYMPTOMS_DIAGNOSE + 2
                    or (top_confidence >= 8 and known_count >= 2 and not ambiguous)
                )

                if should_diagnose and top:
                    reply = build_diagnosis_reply(top, matches, probs, scores, full_context, st.session_state.view_mode)
                    visit["chat"].append(("bot", reply))
                    visit["diagnosis"] = top[0][0]
                    visit["phase"]     = "done"
                    # Visual success indicator
                    st.success(f"✅ Final Diagnosis: {top[0][0]}")
                else:
                    lead = ""
                    if top and top_confidence >= 6:
                        if ambiguous and len(top) >= 2:
                            lead = f"I'm trying to distinguish between {top[0][0]} and {top[1][0]}. Let me ask one more question."
                        else:
                            lead = f"Thank you. I'm considering {top[0][0]} as a possibility."
                    if not ask_next(lead):
                        if top:
                            reply = build_diagnosis_reply(top, matches, probs, scores, full_context, st.session_state.view_mode)
                        else:
                            reply = (
                                "I wasn't able to identify a clear condition.\n"
                                "Please consult a doctor for a thorough examination."
                            )
                        visit["chat"].append(("bot", reply))
                        visit["diagnosis"] = top[0][0] if top else None
                        visit["phase"]     = "done"

            rec["visits"][-1] = visit
            upsert_patient(pid, rec)
            st.session_state["_clear_input"] = True
            st.rerun()

    else:
        # ── Session done ─────────────────────────────────
        if visit.get("diagnosis"):
            st.success(f"✅ Final Diagnosis: {visit['diagnosis']}")

        st.markdown("---")
        report_text = generate_report(rec, visit)

        c1, c2, c3 = st.columns(3)
        with c1:
            if st.button("🔁 Start New Visit", use_container_width=True):
                v = new_visit()
                v["chat"].append(("bot_question",
                    f"Welcome back, {rec['name']}! 🩺\n\nWhat symptoms are you experiencing today?"
                ))
                rec["visits"].append(v)
                upsert_patient(pid, rec)
                st.rerun()
        with c2:
            if st.button("📋 View Full History", use_container_width=True):
                st.session_state.ui_mode = "history"
                st.rerun()
        with c3:
            st.download_button(
                label="📥 Download Report",
                data=report_text,
                file_name=f"{rec['name'].replace(' ','_')}_report_{visit['date'][:10]}.txt",
                mime="text/plain",
                use_container_width=True
            )

# ═══════════════════════════════════════════════════════
# MAIN — HISTORY VIEW
# ═══════════════════════════════════════════════════════

elif st.session_state.ui_mode == "history" and st.session_state.active_pid:
    pid      = st.session_state.active_pid
    patients = load_patients()
    rec      = patients.get(pid)

    if not rec:
        st.session_state.ui_mode = "home"
        st.rerun()

    st.markdown(f"## 📋 Patient History — {rec['name']}")
    st.markdown(f"**Age:** {rec['age']} &nbsp; **Gender:** {rec['gender']} &nbsp; **Registered:** {rec['created_at']}")

    if st.button("← Back to Chat"):
        st.session_state.ui_mode = "chat"
        st.rerun()

    st.markdown("---")

    if rec["visits"]:
        st.markdown("### 🧬 Visit Timeline")
        for i, v in enumerate(rec["visits"]):
            dx    = v.get("diagnosis") or "In progress"
            color = "#3fb950" if v.get("diagnosis") else "#8b949e"
            st.markdown(
                f"<div class='timeline-item'>"
                f"<span style='color:{color}; font-size:1.1rem'>●</span> "
                f"<strong>Visit {i+1}</strong> &nbsp; {v['date']} &nbsp; → &nbsp; "
                f"<span style='color:{color}'>{dx}</span>"
                f"</div>",
                unsafe_allow_html=True
            )
        st.markdown("---")

    if not rec["visits"]:
        st.info("No visits recorded yet.")
    else:
        for i, v in enumerate(reversed(rec["visits"])):
            visit_num = len(rec["visits"]) - i
            dx = v.get("diagnosis") or "In progress"
            with st.expander(f"🩺 Visit {visit_num} — {v['date']} | Dx: {dx}", expanded=(i == 0)):
                for role, msg in v["chat"]:
                    if role == "user":
                        st.markdown(f'<div class="chat-user">🧑 {msg}</div>', unsafe_allow_html=True)
                    elif role == "bot_question":
                        st.markdown(f'<div class="chat-question">🩺 {msg}</div>', unsafe_allow_html=True)
                    else:
                        st.markdown(f'<div class="chat-bot">📋 {msg}</div>', unsafe_allow_html=True)

                report_text = generate_report(rec, v)
                st.download_button(
                    label=f"📥 Download Visit {visit_num} Report",
                    data=report_text,
                    file_name=f"{rec['name'].replace(' ','_')}_visit{visit_num}.txt",
                    mime="text/plain",
                    key=f"dl_{v['visit_id']}"
                )