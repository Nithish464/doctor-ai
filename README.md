Doctor AI — Clinical Decision Support System

An AI-powered system designed to simulate real doctor reasoning using adaptive questioning, probabilistic diagnosis, and multi-patient management.

Features
Doctor-level reasoning (not rule-based)
Conversational diagnosis flow
Probability-based predictions
Risk level detection (urgent / non-urgent)
Multi-patient management system
Persistent visit history (JSON-based EMR)
Voice input support (optional)
Downloadable clinical reports
Analytics dashboard
Example

Input:

peeing a lot and very thirsty

Output:

Primary Diagnosis: Diabetes
Probability: approximately 80%
Differential Diagnosis: Dehydration
Recommended Tests: HbA1c, Blood glucose

Tech Stack

Frontend: Streamlit
Backend: Python
Storage: JSON
AI: OpenAI (optional, optimized usage)
Voice: SpeechRecognition

Installation
git clone https://github.com/your-username/doctor-ai.git
cd doctor-ai
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
Run
streamlit run app.py
Environment Setup

Create a .env file:

OPENAI_API_KEY=your_api_key_here
Project Structure
medical-ai/
│── app.py
│── query.py
│── ingest.py
│── patients.json
│── requirements.txt
│── .env (not uploaded)
│── venv/ (not uploaded)
Disclaimer

This is an AI-based educational tool.
It is not a medical diagnosis system. Always consult a qualified doctor.

Innovation
Simulates doctor reasoning under uncertainty
Uses adaptive questioning strategy
Handles overlapping symptoms intelligently
Provides clinical-style output with reasoning
Author

Developed as an advanced AI and healthcare system prototype.

If you want, I can next:

Convert this into a GitHub README that looks premium
Or make a resume-ready project description
Or build a LinkedIn post to showcase this project
