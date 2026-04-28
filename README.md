🔴 Live Demo
👉 Try Doctor AI Now

An AI-powered clinical decision support system that simulates real doctor reasoning using adaptive questioning, IDF-weighted symptom scoring, and probabilistic diagnosis.


🧠 How It Works
Patient reports symptoms
        ↓
AI asks adaptive follow-up questions (like a real doctor)
        ↓
IDF-weighted scoring + Time/Severity/Age adjustment
        ↓
Probabilistic diagnosis with differential reasoning
        ↓
Recommended tests + Triage decision

✨ Features
FeatureDescription🩺 Adaptive QuestioningAsks focused follow-up questions based on symptoms📊 Probability BreakdownShows likelihood % for each condition🧠 Clinical IntelligenceTime-aware, severity-aware, age-aware scoring🔍 Differential ReasoningExplains why other conditions are ruled out👨‍⚕️ Doctor / Patient ModeClinical view vs simple explanation🚨 Risk MeterDetects urgent vs non-urgent cases📋 Multi-Patient ManagementSave and switch between patients📥 Downloadable ReportsClinical report as .txt file📊 Analytics DashboardDiagnosis distribution across patients🎙️ Voice InputSpeak your symptoms (optional)

💡 Example
Input:
peeing a lot and very thirsty
Output:
🧠 Primary Diagnosis   : Diabetes
   Confidence          : 🟡 Moderate–High (Lab confirmation needed)
   Probability         : ~80%

📊 Probability Breakdown:
  Diabetes        ████████████████░░░░ 80.0%
  Dehydration     ███░░░░░░░░░░░░░░░░░ 12.0%
  Anemia          █░░░░░░░░░░░░░░░░░░░  5.0%
  Hypertension    █░░░░░░░░░░░░░░░░░░░  3.0%

📌 Recommended Tests: HbA1c + Fasting blood glucose
🟢 Non-urgent — Schedule a doctor visit soon

🔬 AI Engine
IDF-Weighted Symptom Scoring
Rarer symptoms get higher weight — just like real clinical reasoning.
pythondef idf(symptom):
    return round(math.log(len(disease_map) / symptom_freq[symptom]) + 1, 3)
Intelligence Layer — Time + Severity + Age
python# Acute onset → Dehydration more likely
if duration == "acute" and disease == "Dehydration":
    score *= 1.35

# Age > 40 → Hypertension risk boost
if patient_age > 40 and disease == "Hypertension":
    score *= 1.25

🏗️ Tech Stack
LayerTechnologyFrontendStreamlitBackendPythonAI EngineCustom IDF-weighted scoring + Clinical intelligenceStorageSession state (cloud-compatible)VoiceSpeechRecognition (optional)ReportsDownloadable .txt clinical reports

🚀 Run Locally
bashgit clone https://github.com/Nithish464/doctor-ai.git
cd doctor-ai
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
Environment Setup (Optional — for AI insights)
Create a .env file:
OPENAI_API_KEY=your_api_key_here

Note: OpenAI key is optional. App works fully without it.


📁 Project Structure
doctor-ai/
├── app.py              # Main application
├── query.py            # Query engine
├── ingest.py           # PDF ingestion pipeline
├── requirements.txt    # Dependencies
├── .env                # API keys (not uploaded)
└── venv/               # Virtual environment (not uploaded)

🏆 Innovation

Simulates doctor reasoning under uncertainty — not just rule matching
Uses adaptive questioning strategy — asks only relevant questions
Handles overlapping symptoms intelligently across conditions
Provides clinical-style output with full differential reasoning
Time-aware scoring — acute vs chronic changes diagnosis priority
Age-aware scoring — risk factors adjust based on patient age


⚠️ Disclaimer
This is an educational AI tool — not a substitute for professional medical advice. Always consult a qualified doctor for diagnosis and treatment.

👨‍💻 Author
Nithish — AI Engineer

Developed as an advanced AI and healthcare system prototype.