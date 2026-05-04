import streamlit as st
from nfl_agent import initialize_messages, get_agent_response
from nfl_tools import get_dataset_summary

st.set_page_config(
    page_title="DraftScout AI",
    page_icon="🏈",
    layout="wide"
)

st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(180deg, #09111f 0%, #0f1d35 55%, #13294b 100%);
        color: white;
    }

    .main-title {
        font-size: 3rem;
        font-weight: 800;
        color: white;
        margin-bottom: 0.2rem;
    }

    .subtitle {
        font-size: 1.5rem;
        font-weight: 600;
        color: #dce6f7;
        margin-bottom: 1rem;
    }

    .hero-box {
        background: rgba(255,255,255,0.07);
        padding: 18px;
        border-radius: 18px;
        border: 1px solid rgba(255,255,255,0.10);
        margin-bottom: 20px;
    }

    .hero-text {
        font-size: 1rem;
        color: #e5ecf6;
        line-height: 1.6;
    }
    </style>
    """,
    unsafe_allow_html=True
)

with st.sidebar:
    st.image("draftscout_logo.png", use_container_width=True)
    st.markdown("## DraftScout AI")
    st.markdown("**NFL Prospect Athleticism Evaluator**")


    if st.button("Clear chat"):
        st.session_state.messages = initialize_messages()
        st.session_state.chat_history = [
            {
                "role": "assistant",
                "content": (
                    "I’m DraftScout AI, your NFL prospect athleticism evaluator. "
                    "Ask me about combine drills, position-specific athletic traits, "
                    "or scouting-style athletic summaries."
                ),
            }
        ]
        st.rerun()

col1, col2 = st.columns([1, 3])

with col1:
    st.image("draftscout_logo.png", use_container_width=True)

with col2:
    st.markdown('<div class="main-title">DRAFTSCOUT AI</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">NFL Prospect Athleticism Evaluator</div>', unsafe_allow_html=True)


if "messages" not in st.session_state:
    st.session_state.messages = initialize_messages()

if "chat_history" not in st.session_state:
    st.session_state.chat_history = [
        {
            "role": "assistant",
            "content": (
                "I’m DraftScout AI, your NFL prospect athleticism evaluator. "
                "I can explain what traits matter by position, discuss combine drills, "
                "and provide scouting-style athletic summaries."
            ),
        }
    ]

st.markdown("### Chat with DraftScout AI")

for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

user_input = st.chat_input("Ask DraftScout AI a question...")

if user_input:
    user_text = str(user_input)

    st.session_state.chat_history.append(
        {"role": "user", "content": user_text}
    )

    with st.chat_message("user"):
        st.markdown(user_text)

    assistant_response, updated_messages = get_agent_response(
        st.session_state.messages,
        user_text
    )
    st.session_state.messages = updated_messages

    st.session_state.chat_history.append(
        {"role": "assistant", "content": assistant_response}
    )

    with st.chat_message("assistant"):
        st.markdown(assistant_response)

st.markdown("---")
st.markdown("### Data + Tools Loaded")

try:
    summary = get_dataset_summary()
    st.success(
        f"Loaded {summary['players']} player records "
        f"from {summary['years']} across {summary['positions']} position groups."
    )
except Exception as e:
    st.error(f"Data failed to load: {e}")

st.markdown("### Required Project Tools")
st.markdown(
    """
    ✅ Player lookup tool  
    ✅ Trait grading tool  
    ✅ Player comparison tool  
    ✅ Position ranking tool  
    ✅ RAG scouting-context tool  
    """
)

st.markdown("### Try These Prompts")
st.caption("Compare Calvin Austin and Jordan Addison")
st.caption("Give me a scouting report for Deonte Banks")
st.caption("Rank the top WRs in 2024")
st.caption("What traits matter most for cornerbacks?")