"""
app.py — Brew Buddy Streamlit Web UI for Daily Brew

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import html

import streamlit as st
from dotenv import load_dotenv

from baseline import get_client
from optimized import KBRetriever, ask_optimized

load_dotenv()

MODEL_NAME = "gemini-3.5-flash-lite"

st.set_page_config(
    page_title="Brew Buddy — Daily Brew Assistant",
    page_icon="☕",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Strict Warm Coffee Theme CSS (#3E2723, #F5EBE0, #D7CCC8, #EFEBE9)
# Responsive across desktop (1440px), tablet (768px), and phone (375px)
# ---------------------------------------------------------------------------
CUSTOM_CSS = """
<style>
/* Hide ONLY top-right Deploy button & 3-dot MainMenu — never hide stHeader/stToolbar/sidebar toggles */
#MainMenu,
[data-testid="stMainMenu"],
[data-testid="stAppDeployButton"],
.stDeployButton {
    display: none !important;
    visibility: hidden !important;
}

/* Prevent horizontal scrolling on all screen widths */
html,
body,
.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"] {
    overflow-x: hidden !important;
    max-width: 100vw !important;
}

/* Main creamy beige canvas */
.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
[data-testid="stHeader"] {
    background-color: #F5EBE0 !important;
    color: #241614 !important;
}

[data-testid="stHeader"] {
    border-bottom: 1px solid #D7CCC8;
    visibility: visible !important;
}

[data-testid="stToolbar"] {
    visibility: visible !important;
}

/* Collapsed sidebar expand button (>>): always visible top-left in dark espresso (#3E2723) + crisp white icon */
[data-testid="collapsedControl"],
[data-testid="stSidebarCollapsedControl"],
[data-testid="stExpandSidebarButton"] {
    visibility: visible !important;
    opacity: 1 !important;
    z-index: 999999 !important;
}

[data-testid="collapsedControl"],
[data-testid="stSidebarCollapsedControl"],
[data-testid="collapsedControl"] button,
[data-testid="stSidebarCollapsedControl"] button,
[data-testid="stExpandSidebarButton"],
[data-testid="stExpandSidebarButton"] button {
    background-color: #3E2723 !important;
    color: #FFFFFF !important;
    border: 1px solid #6D4C41 !important;
    border-radius: 10px !important;
    min-width: 40px !important;
    min-height: 40px !important;
    box-shadow: 0 2px 8px rgba(62, 39, 35, 0.24) !important;
}

[data-testid="collapsedControl"]:hover,
[data-testid="stSidebarCollapsedControl"]:hover,
[data-testid="stExpandSidebarButton"]:hover,
[data-testid="collapsedControl"] button:hover,
[data-testid="stSidebarCollapsedControl"] button:hover,
[data-testid="stExpandSidebarButton"] button:hover {
    background-color: #4E342E !important;
    border-color: #D7CCC8 !important;
}

[data-testid="collapsedControl"] svg,
[data-testid="stSidebarCollapsedControl"] svg,
[data-testid="stExpandSidebarButton"] svg {
    color: #FFFFFF !important;
    fill: #FFFFFF !important;
    stroke: #FFFFFF !important;
}

[data-testid="collapsedControl"] span,
[data-testid="stSidebarCollapsedControl"] span,
[data-testid="stExpandSidebarButton"] span,
[data-testid="stExpandSidebarButton"] [data-testid="stIconMaterial"] {
    color: #FFFFFF !important;
}

/* Sidebar: Rich dark coffee-brown (#3E2723) with crisp white text */
[data-testid="stSidebar"],
[data-testid="stSidebar"] > div:first-child {
    background-color: #3E2723 !important;
    color: #FFFFFF !important;
    border-right: 1px solid #2B1A17 !important;
}

/* Sidebar spacing so Clear Conversation button is always fully visible */
[data-testid="stSidebarUserContent"] {
    padding: 1rem 1rem 2rem 1rem !important;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] div {
    color: #FFFFFF !important;
}

/* Sidebar collapse button inside open sidebar */
[data-testid="stSidebarCollapseButton"] button {
    background-color: #4E342E !important;
    color: #FFFFFF !important;
    border: 1px solid #6D4C41 !important;
    border-radius: 8px !important;
    min-width: 38px !important;
    min-height: 38px !important;
}

[data-testid="stSidebarCollapseButton"] svg,
[data-testid="stSidebarCollapseButton"] span,
[data-testid="stSidebarCollapseButton"] [data-testid="stIconMaterial"] {
    color: #FFFFFF !important;
    fill: #FFFFFF !important;
}

/* Clean coffee cup logo badge above sidebar title */
.sidebar-brand {
    display: flex;
    flex-direction: column;
    align-items: flex-start;
    gap: 8px;
    padding: 4px 0 6px 0;
}

.sidebar-logo-badge {
    width: 52px;
    height: 52px;
    border-radius: 14px;
    background-color: #2B1A17;
    border: 1.5px solid #6D4C41;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 26px;
    line-height: 1;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.2);
}

.sidebar-brand-title {
    font-size: 24px;
    font-weight: 700;
    color: #FFFFFF !important;
    line-height: 1.15;
    margin: 0;
}

/* Sidebar quick-question & action buttons */
[data-testid="stSidebar"] .stButton > button {
    width: 100%;
    text-align: left;
    justify-content: flex-start;
    background-color: #4E342E !important;
    color: #FFFFFF !important;
    border: 1px solid #6D4C41 !important;
    border-radius: 10px !important;
    padding: 10px 12px !important;
    font-size: 13.5px !important;
    font-weight: 500 !important;
    white-space: normal !important;
    overflow-wrap: anywhere !important;
    transition: background-color 0.18s ease, border-color 0.18s ease;
}

[data-testid="stSidebar"] .stButton > button:hover {
    background-color: #5D4037 !important;
    border-color: #D7CCC8 !important;
    color: #FFFFFF !important;
}

/* Chat page header */
.brew-header {
    border-bottom: 1px solid #D7CCC8;
    padding-bottom: 14px;
    margin-bottom: 20px;
}

.brew-title {
    font-size: 30px;
    font-weight: 700;
    color: #3E2723 !important;
    margin: 0;
    line-height: 1.2;
}

/* WhatsApp / Instagram Style Chat Alignment */
.chat-row {
    display: flex;
    width: 100%;
    max-width: 100%;
    margin-bottom: 14px;
    box-sizing: border-box;
}

.chat-row-user {
    justify-content: flex-end;
}

.chat-row-assistant {
    justify-content: flex-start;
}

.chat-bubble {
    max-width: 74%;
    padding: 13px 17px;
    font-size: 15.5px;
    line-height: 1.55;
    word-wrap: break-word;
    overflow-wrap: anywhere;
    word-break: break-word;
    box-sizing: border-box;
    box-shadow: 0 1px 2px rgba(62, 39, 35, 0.08);
}

/* User bubble: Right-aligned, exact sidebar dark coffee brown (#3E2723) + crisp white text */
.chat-bubble-user {
    background-color: #3E2723;
    color: #FFFFFF !important;
    border-radius: 18px 18px 4px 18px;
}

/* Assistant bubble: Left-aligned, light cream/latte (#EFEBE9) + dark espresso text */
.chat-bubble-assistant {
    background-color: #EFEBE9;
    color: #241614 !important;
    border: 1px solid #D7CCC8;
    border-radius: 18px 18px 18px 4px;
}

.chat-sender {
    font-size: 11.5px;
    font-weight: 600;
    margin-bottom: 4px;
    opacity: 0.8;
}

/* -------------------------------------------------------------------------
   Bottom Chat Input Box Styling
   Removes ALL white inner strips/backgrounds; solid #3E2723 container,
   subtle border, crisp #FFFFFF 18px input text and placeholder.
   ------------------------------------------------------------------------- */
[data-testid="stBottom"],
[data-testid="stBottom"] > div,
[data-testid="stBottomBlockContainer"] {
    background-color: #F5EBE0 !important;
    background: #F5EBE0 !important;
    border-top: 1px solid #D7CCC8 !important;
    padding-top: 10px !important;
    padding-bottom: 14px !important;
    max-width: 100vw !important;
    box-sizing: border-box !important;
}

[data-testid="stChatInput"] {
    background-color: #3E2723 !important;
    background: #3E2723 !important;
    border: 1.5px solid #6D4C41 !important;
    border-radius: 16px !important;
    box-shadow: 0 4px 14px rgba(62, 39, 35, 0.16) !important;
    padding: 4px 8px !important;
    max-width: 100% !important;
    box-sizing: border-box !important;
}

[data-testid="stChatInput"] > div,
[data-testid="stChatInput"] > div > div,
[data-testid="stChatInput"] [data-baseweb="base-input"],
[data-testid="stChatInput"] [data-baseweb="textarea"] {
    background-color: #3E2723 !important;
    background: #3E2723 !important;
    border: none !important;
    box-shadow: none !important;
}

[data-testid="stChatInput"] textarea,
[data-testid="stChatInputTextArea"] {
    background-color: #3E2723 !important;
    background: #3E2723 !important;
    color: #FFFFFF !important;
    caret-color: #FFFFFF !important;
    font-size: 18px !important;
    font-weight: 500 !important;
    line-height: 1.45 !important;
    padding: 10px 12px !important;
}

[data-testid="stChatInput"] textarea::placeholder,
[data-testid="stChatInputTextArea"]::placeholder {
    color: #FFFFFF !important;
    opacity: 0.85 !important;
    font-size: 18px !important;
    font-weight: 500 !important;
}

[data-testid="stChatInputSubmitButton"],
[data-testid="stChatInput"] button {
    background-color: #5D4037 !important;
    color: #FFFFFF !important;
    border-radius: 10px !important;
    border: 1px solid #6D4C41 !important;
}

[data-testid="stChatInputSubmitButton"]:hover,
[data-testid="stChatInput"] button:hover {
    background-color: #6D4C41 !important;
    color: #FFFFFF !important;
}

[data-testid="stChatInput"] svg {
    fill: #FFFFFF !important;
    color: #FFFFFF !important;
}

/* Tablets and phones */
@media (max-width: 768px) {
    .block-container,
    [data-testid="stMainBlockContainer"] {
        padding: 1rem 0.75rem 6rem 0.75rem !important;
    }
    .brew-title {
        font-size: 22px;
    }
    .chat-bubble {
        max-width: 90%;
        font-size: 14.5px;
        padding: 10px 13px;
    }
    [data-testid="stChatInput"] textarea,
    [data-testid="stChatInputTextArea"] {
        font-size: 16px !important;
    }
    [data-testid="stChatInput"] textarea::placeholder,
    [data-testid="stChatInputTextArea"]::placeholder {
        font-size: 15px !important;
    }
}

/* Small phones */
@media (max-width: 480px) {
    .chat-bubble {
        max-width: 94%;
    }
    .brew-title {
        font-size: 20px;
    }
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

SAMPLE_QUESTIONS = [
    "cold brew kitne din chalega?",
    "Where is my order #DB-48219? Check my order status.",
    "How much caffeine is in cold brew vs instant coffee?",
    "I am 5 months pregnant. Can I drink Daily Brew cold brew?",
    "Any first-order discount code and free shipping info?",
    "cold brew ghar pe kaise banau?",
]


@st.cache_resource
def init_resources():
    client = get_client()
    retriever = KBRetriever()
    return client, retriever


# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Welcome to Daily Brew! I'm Brew Buddy. Ask me anything about our "
                "cold brew, coffee beans, brewing ratios, caffeine, offers, or orders "
                "— in English or Hinglish."
            ),
        }
    ]

if "pending_question" not in st.session_state:
    st.session_state.pending_question = None

# ---------------------------------------------------------------------------
# Sidebar: Dark Coffee Brown (#3E2723) — Logo, Title, Quick Questions, Clear
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        '<div class="sidebar-brand">'
        '<div class="sidebar-logo-badge">☕</div>'
        '<div class="sidebar-brand-title">Brew Buddy</div>'
        '</div>',
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.markdown("### Quick Questions")
    for idx, sample_q in enumerate(SAMPLE_QUESTIONS):
        if st.button(sample_q, key=f"quick_q_{idx}"):
            st.session_state.pending_question = sample_q

    st.markdown("---")
    if st.button("Clear Conversation", key="clear_chat"):
        st.session_state.messages = [st.session_state.messages[0]]
        st.rerun()

# ---------------------------------------------------------------------------
# Main Chat Area
# ---------------------------------------------------------------------------
st.markdown(
    '<div class="brew-header">'
    '<div class="brew-title">☕ Daily Brew · Brew Buddy</div>'
    '</div>',
    unsafe_allow_html=True,
)


def render_chat_bubble(role: str, content: str) -> None:
    safe_text = html.escape(content).replace("\n", "<br>")
    if role == "user":
        bubble_html = (
            '<div class="chat-row chat-row-user">'
            '<div class="chat-bubble chat-bubble-user">'
            '<div class="chat-sender">You</div>'
            f'<div>{safe_text}</div>'
            '</div>'
            '</div>'
        )
    else:
        bubble_html = (
            '<div class="chat-row chat-row-assistant">'
            '<div class="chat-bubble chat-bubble-assistant">'
            '<div class="chat-sender">Brew Buddy</div>'
            f'<div>{safe_text}</div>'
            '</div>'
            '</div>'
        )
    st.markdown(bubble_html, unsafe_allow_html=True)


for msg in st.session_state.messages:
    render_chat_bubble(msg["role"], msg["content"])

# Capture input either from quick button or bottom st.chat_input
typed_prompt = st.chat_input("Ask Brew Buddy about cold brew, brewing, caffeine, or orders...")
active_prompt = typed_prompt or st.session_state.pending_question
if st.session_state.pending_question:
    st.session_state.pending_question = None

if active_prompt:
    st.session_state.messages.append({"role": "user", "content": active_prompt})
    render_chat_bubble("user", active_prompt)

    try:
        client, retriever = init_resources()
        with st.spinner("Brewing your answer..."):
            result = ask_optimized(active_prompt, client=client, retriever=retriever)

        st.session_state.messages.append(
            {"role": "assistant", "content": result["answer"]}
        )
        st.rerun()
    except Exception as exc:
        st.error(
            f"Could not reach Gemini API ({MODEL_NAME}): {exc}. Make sure GEMINI_API_KEY is set in your .env file."
        )
