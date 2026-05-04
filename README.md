# DraftScout AI

DraftScout AI is an NFL prospect athleticism evaluator built with Python, Streamlit, and OpenAI.

## Features

- Loads NFL Combine data from 2020–2026
- Looks up individual player combine results
- Grades athletic traits such as speed, explosiveness, agility, strength, and size
- Compares players side by side
- Ranks players by position and draft year
- Provides scouting-style explanations using position-specific context

## Tools Used

- Player lookup tool
- Trait grading tool
- Player comparison tool
- Position ranking tool
- RAG scouting-context tool

## How to Run

```bash
pip install -r requirements.txt
streamlit run app.py
