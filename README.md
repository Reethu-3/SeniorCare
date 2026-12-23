# SeniorCare public demonstration

A caregiver-awareness research prototype. The dashboard includes 12 selectable synthetic profiles. All activity examples and model
training data in this public version are synthetic. This version contains no
participant recordings or models trained on participant data.

## Run

    pip install -r requirements.txt
    python dashboard/make_sample_data.py
    streamlit run dashboard/app.py

## Features

Explore the activity overview, synthetic prediction lab, model studio,
walking-change scenarios, session-only journal and care guidance assistant.
The assistant provides a local guidance library. Optional AI responses can be
enabled with an OPENAI_API_KEY environment variable or Streamlit secret.
Users must opt in before a question is sent. API use may incur charges.

SeniorCare does not diagnose illness or provide emergency monitoring. The
synthetic model scores do not establish performance with older adults.
