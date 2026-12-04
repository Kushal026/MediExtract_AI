# MediExtract AI – Clinical NLP Information Extraction

A deployable Streamlit prototype that extracts diseases, symptoms, medications, allergies, treatment mentions and candidate relationships from free-text clinical notes.

## Run locally

1. Install Python 3.10 or newer.
2. Open a terminal in this folder.
3. Create and activate a virtual environment (recommended).
4. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

5. Start the app:

   ```bash
   streamlit run app.py
   ```

6. Open the local URL printed by Streamlit (usually http://localhost:8501).

## Deploy on Streamlit Community Cloud

1. Create a GitHub repository, for example `MediExtract-AI`.
2. Upload `app.py`, `requirements.txt`, and `README.md` to the repository root.
3. Sign in at https://share.streamlit.io/ using GitHub.
4. Choose **Create app**, select your repository and branch.
5. Set the main file path to `app.py`.
6. Click **Deploy**. Streamlit Cloud installs packages from `requirements.txt`.

## Dynamic demo input

Patient reports fever, persistent cough and headache. The patient is diagnosed with influenza. Prescribed Paracetamol 500mg twice daily. Patient is allergic to Penicillin. Recommended adequate rest and hydration.

Change the note and click **Analyze clinical note**. The output is generated from the submitted text.

## Extending the vocabulary

Open `app.py` and edit the `TERMS` dictionary near the top. Add canonical terms and aliases under `DISEASE`, `SYMPTOM`, `MEDICATION`, or `TREATMENT`.

## Important limitations

This is a small educational prototype using spaCy's blank English tokenizer, EntityRuler phrase matching, aliases, regular expressions and simple context rules. It is not a trained clinical NER model, comprehensive clinical terminology mapper, or clinically validated system. It may miss unseen terminology and may misinterpret negation, dosage, or relationships. Do not use it for patient care or treatment decisions. Avoid uploading identifiable patient information to a public deployment.
