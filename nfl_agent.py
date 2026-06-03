from openai import OpenAI
import streamlit as st

from nfl_tools import build_tool_context


st.set_page_config(page_title="DRAFTSCOUT AI", page_icon="🤖")

st.title("DRAFTSCOUT AI")

st.sidebar.header("API Key Required")

api_key = st.sidebar.text_input(
    "Enter your OpenAI API key",
    type="password",
    help="Your key is used only for this session and is not stored by this app."
)

if not api_key:
    st.info("Enter your own OpenAI API key in the sidebar to use the chatbot.")
    st.stop()

client = OpenAI(api_key=api_key)

MODEL = "gpt-4o-mini"

SYSTEM_PROMPT = """
You are DraftScout AI, an NFL prospect athleticism evaluator.

Purpose:
- Help users understand and compare the athletic profiles of NFL draft prospects.
- Focus on combine-based athletic evaluation, not full film scouting.
- Explain how athletic testing relates to football roles and positional demands.

You have access to deterministic project tools:
1. Player lookup tool
2. Trait grading tool
3. Player comparison tool
4. Position ranking tool
5. RAG scouting-context retrieval tool

Important rules:
- Use the retrieved tool context when it is provided.
- Do not invent player measurements, grades, rankings, or draft information.
- If a metric is missing, say it is missing.
- If a grade is based on limited testing data, explain that clearly.
- Athleticism is only one part of prospect evaluation.
- Keep answers scouting-style, direct, and useful.

Preferred response format when player data is available:
### Overview
### Combine Data
### Trait Breakdown
### Positional Context
### Strengths
### Concerns
### Final Take
"""


def initialize_messages():
    return [{"role": "system", "content": SYSTEM_PROMPT}]


def get_agent_response(messages, user_input):
    tool_context = build_tool_context(user_input)

    grounded_user_message = f"""
User question:
{user_input}

Retrieved project tool context:
{tool_context}

Answer instructions:
- Base your answer on the retrieved project tool context when available.
- Mention which tools were used naturally in the answer.
- Do not make up missing data.
- Use football scouting language.
- Be concise but complete.
"""

    messages.append({"role": "user", "content": grounded_user_message})

    response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        temperature=0.3,
    )

    assistant_message = response.choices[0].message.content
    messages.append({"role": "assistant", "content": assistant_message})

    return assistant_message, messages
