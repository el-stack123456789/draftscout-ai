# DraftScout AI

DraftScout AI is an NFL prospect athleticism evaluator built with Python, Streamlit, and the OpenAI API.

## Live Demo

[Try the Streamlit app here](https://nfldraftscoutai.streamlit.app/)

The Streamlit demo requires users to enter their own OpenAI API key in the sidebar.

This app does not store API keys, and no OpenAI API key is included in this repository.

## Features

- Loads NFL Combine data from 2020–2026
- Looks up individual player combine results
- Grades athletic traits such as speed, explosiveness, agility, strength, and size
- Compares players side by side
- Ranks players by position and draft year
- Provides scouting-style explanations using position-specific context

## Tools Used

- Python
- Streamlit
- OpenAI API
- Pandas
- Custom player lookup tool
- Custom trait grading tool
- Custom player comparison tool
- Custom position ranking tool
- Custom RAG scouting-context tool

## How to Run Locally

1. Clone the repository:

```bash
git clone YOUR_GITHUB_REPO_LINK
cd YOUR_REPO_FOLDER
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the Streamlit app:

```bash
streamlit run app.py
```

4. Enter your own OpenAI API key in the Streamlit sidebar.
