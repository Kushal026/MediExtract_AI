import json
import re
from datetime import datetime
from pathlib import Path

import pandas as pd
import spacy
import streamlit as st
from spacy.pipeline import EntityRuler

st.set_page_config(page_title="MediExtract AI", page_icon="🩺", layout="wide")

# -------------------- Clinical terminology --------------------
# This is a small demonstration vocabulary, not a comprehensive medical ontology.
TERMS = {
    "DISEASE": {
        "influenza": ["flu"],
        "diabetes": ["diabetes mellitus", "type 1 diabetes", "type 2 diabetes"],
        "hypertension": ["high blood pressure"],
        "asthma": [],
        "pneumonia": [],
        "bronchitis": [],
        "migraine": [],
        "covid-19": ["covid", "coronavirus disease 2019"],
        "common cold": ["cold"],
        "arthritis": [],
        "anemia": ["anaemia"],
        "heart failure": [],
        "tuberculosis": ["tb"],
        "gastroenteritis": [],
    },
    "SYMPTOM": {
        "fever": ["high temperature"],
        "cough": ["coughing"],
        "headache": [],
        "sore throat": [],
        "shortness of breath": ["breathlessness", "difficulty breathing"],
        "chest pain": [],
        "fatigue": ["tiredness", "exhaustion"],
        "nausea": [],
        "vomiting": [],
        "diarrhea": ["diarrhoea", "loose stools"],
        "abdominal pain": ["stomach pain"],
        "dizziness": [],
        "rash": ["skin rash"],
        "runny nose": [],
        "body ache": ["body aches", "muscle pain"],
        "swelling": [],
        "wheezing": [],
        "loss of appetite": [],
    },
    "MEDICATION": {
        "paracetamol": ["acetaminophen", "tylenol"],
        "ibuprofen": ["advil", "motrin"],
        "amoxicillin": [],
        "azithromycin": [],
        "metformin": [],
        "insulin": [],
        "cetirizine": [],
        "aspirin": [],
        "omeprazole": [],
        "penicillin": [],
        "salbutamol": ["albuterol"],
        "atorvastatin": [],
        "amlodipine": [],
    },
    "TREATMENT": {
        "adequate rest": ["rest"],
        "hydration": ["drink plenty of fluids", "fluids"],
        "physiotherapy": ["physical therapy"],
        "wound dressing": ["dressing"],
        "oxygen therapy": ["oxygen"],
        "ice pack": ["ice application"],
        "warm saline gargle": ["salt water gargle"],
        "blood glucose monitoring": ["monitor blood sugar"],
    },
}

def build_nlp():
    nlp = spacy.blank("en")
    nlp.add_pipe("sentencizer")
    ruler = nlp.add_pipe("entity_ruler")
    patterns = []
    for label, entries in TERMS.items():
        for canonical, aliases in entries.items():
            for phrase in [canonical] + aliases:
                patterns.append({
                    "label": label,
                    "pattern": [{"LOWER": token} for token in phrase.split()],
                    "id": canonical
                })
    ruler.add_patterns(patterns)
    return nlp

NLP = build_nlp()

NEGATION_CUES = [
    "no", "not", "denies", "denied", "without", "negative for",
    "no evidence of", "does not have", "never had"
]
UNCERTAINTY_CUES = ["possible", "possibly", "suspected", "疑", "rule out", "may have"]

def sentence_for_span(doc, ent):
    for sent in doc.sents:
        if sent.start <= ent.start and ent.end <= sent.end:
            return sent.text.strip()
    return doc.text.strip()

def status_for_entity(sentence, entity_text):
    s = sentence.lower()
    start = max(0, s.find(entity_text.lower()) - 45)
    context = s[start:s.find(entity_text.lower()) if s.find(entity_text.lower()) >= 0 else len(s)]
    # Look for a negation cue close before the entity.
    if any(re.search(r"\b" + re.escape(cue) + r"\b", context) for cue in NEGATION_CUES):
        return "Negated"
    if any(cue in s for cue in UNCERTAINTY_CUES):
        return "Uncertain"
    return "Present / mentioned"

def clean_dosage(text, start, end):
    window = text[end:min(len(text), end + 35)]
    match = re.match(r"\s*(\d+(?:\.\d+)?\s*(?:mg|mcg|g|ml|mL|units?)(?:\s*/\s*(?:day|daily|dose))?)", window, re.I)
    return match.group(1) if match else ""

def extract_note(note):
    doc = NLP(note)
    entities = []
    seen = set()

    for ent in doc.ents:
        sentence = sentence_for_span(doc, ent)
        canonical = ent.ent_id_ or ent.text.lower()
        extra = clean_dosage(note, ent.start_char, ent.end_char) if ent.label_ == "MEDICATION" else ""
        key = (ent.label_, canonical, status_for_entity(sentence, ent.text))
        if key in seen:
            continue
        seen.add(key)
        entities.append({
            "Category": ent.label_.title(),
            "Extracted term": canonical.title(),
            "Mentioned text": ent.text,
            "Dosage": extra,
            "Status": status_for_entity(sentence, ent.text),
            "Context": sentence
        })

    # Allergy relation: only classify an extracted medication/substance as an allergy
    # when allergy language occurs in the same sentence.
    allergy_terms = []
    for item in entities:
        if item["Category"] == "Medication":
            ctx = item["Context"].lower()
            if re.search(r"\b(allergic to|allergy to|allergy|allergic)\b", ctx):
                allergy_terms.append(item["Extracted term"])
    for item in entities:
        if item["Category"] == "Medication" and item["Extracted term"] in allergy_terms:
            item["Category"] = "Allergy"

    # Simple context-based relationships; these are candidate relations, not clinical conclusions.
    relations = []
    for sent in doc.sents:
        s = sent.text.strip()
        low = s.lower()
        sent_ents = [e for e in doc.ents if e.start >= sent.start and e.end <= sent.end]
        diseases = [e.ent_id_ or e.text for e in sent_ents if e.label_ == "DISEASE"]
        symptoms = [e.ent_id_ or e.text for e in sent_ents if e.label_ == "SYMPTOM"]
        meds = [e.ent_id_ or e.text for e in sent_ents if e.label_ == "MEDICATION"]
        treatments = [e.ent_id_ or e.text for e in sent_ents if e.label_ == "TREATMENT"]

        if symptoms:
            for symptom in symptoms:
                relations.append({"Relationship": "Patient has symptom", "Subject": "Patient", "Object": symptom.title(), "Evidence": s})
        if diseases:
            for disease in diseases:
                relations.append({"Relationship": "Diagnosis mentioned", "Subject": "Patient", "Object": disease.title(), "Evidence": s})
        if meds and re.search(r"\b(prescribed|started on|taking|administered|given)\b", low):
            for med in meds:
                relations.append({"Relationship": "Medication prescribed/used", "Subject": "Patient", "Object": med.title(), "Evidence": s})
        if meds and re.search(r"\b(allergic to|allergy to|allergy|allergic)\b", low):
            for med in meds:
                relations.append({"Relationship": "Patient allergic to", "Subject": "Patient", "Object": med.title(), "Evidence": s})
        if treatments and re.search(r"\b(recommend|advised|instructed|treatment|encourage)\b", low):
            for treatment in treatments:
                relations.append({"Relationship": "Treatment recommendation", "Subject": "Care plan", "Object": treatment.title(), "Evidence": s})

    # Preserve the actual recommendation sentence as a treatment item when a known term is present.
    recommendations = []
    for sent in doc.sents:
        if re.search(r"\b(recommend|recommended|advised|instructed|treatment plan|encourage)\b", sent.text, re.I):
            recommendations.append(sent.text.strip())

    return {
        "entities": entities,
        "relationships": relations,
        "recommendations": recommendations,
        "sentences": [s.text.strip() for s in doc.sents if s.text.strip()]
    }

# -------------------- Interface --------------------
st.title("🩺 MediExtract AI")
st.caption("Clinical NLP Information Extraction • Prototype")
st.info("For demonstration and educational use only. This tool extracts text patterns; it does not diagnose, validate prescriptions, or replace clinician review.")

with st.sidebar:
    st.header("About this prototype")
    st.write("Hybrid rule-based NLP using spaCy EntityRuler, terminology aliases, context rules and dosage patterns.")
    st.write("Supported categories: diseases, symptoms, medications, allergies and treatment recommendations.")
    st.divider()
    st.caption("The built-in vocabulary is intentionally small and can be extended in app.py.")

example = (
    "Patient reports fever, persistent cough and headache. "
    "The patient is diagnosed with influenza. "
    "Prescribed Paracetamol 500mg twice daily. "
    "Patient is allergic to Penicillin. "
    "Recommended adequate rest and hydration."
)

if "clinical_note" not in st.session_state:
    st.session_state.clinical_note = example

st.subheader("1. Enter clinical note")
note = st.text_area(
    "Paste or type an unstructured clinical note",
    key="clinical_note",
    height=180,
    placeholder="Example: Patient has fever and cough. Prescribed Paracetamol..."
)
col_a, col_b = st.columns([1, 1])
with col_a:
    analyze = st.button("🔍 Analyze clinical note", type="primary", use_container_width=True)
with col_b:
    clear = st.button("Clear note", use_container_width=True)

if clear:
    st.session_state.clinical_note = ""
    st.rerun()

if analyze:
    if not note.strip():
        st.warning("Please enter a clinical note first.")
    else:
        result = extract_note(note)
        st.session_state["last_result"] = result
        st.session_state["last_note"] = note

if "last_result" in st.session_state:
    result = st.session_state["last_result"]
    st.divider()
    st.subheader("2. Extracted clinical information")

    counts = {}
    for item in result["entities"]:
        counts[item["Category"]] = counts.get(item["Category"], 0) + 1
    categories = ["Disease", "Symptom", "Medication", "Allergy", "Treatment"]
    cols = st.columns(5)
    for col, category in zip(cols, categories):
        col.metric(category, counts.get(category, 0))

    if result["entities"]:
        st.dataframe(pd.DataFrame(result["entities"]), use_container_width=True, hide_index=True)
    else:
        st.warning("No terms from the current demonstration vocabulary were detected. Try the sample note or add terms to the vocabulary in app.py.")

    st.subheader("3. Relationship extraction")
    if result["relationships"]:
        st.dataframe(pd.DataFrame(result["relationships"]), use_container_width=True, hide_index=True)
    else:
        st.write("No supported relationships were identified in the submitted note.")

    st.subheader("4. Treatment recommendation sentences")
    if result["recommendations"]:
        for rec in result["recommendations"]:
            st.write("• " + rec)
    else:
        st.write("No recommendation sentence detected.")

    payload = {
        "application": "MediExtract AI",
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "input_note": st.session_state["last_note"],
        **result
    }
    st.download_button(
        "⬇️ Download extraction as JSON",
        data=json.dumps(payload, indent=2, ensure_ascii=False),
        file_name="mediextract_results.json",
        mime="application/json",
        use_container_width=False
    )

st.divider()
st.caption("Prototype limitation: extraction depends on the included terminology and context rules. Negation and relations may be misclassified. Always verify outputs against the original note.")
