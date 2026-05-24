import os
import time
from html import escape

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"

import streamlit as st
from langchain.memory import ConversationBufferMemory

from rag_backend import process_context, stream_answer


st.set_page_config(
    page_title="RAG Chat",
    page_icon="AI",
    layout="centered",
    initial_sidebar_state="collapsed",
)


st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --bg: #0c0f14;
    --panel: rgba(20, 24, 31, 0.78);
    --line: rgba(255, 255, 255, 0.11);
    --text: #f4f6fb;
    --muted: #a5adba;
    --accent: #10a37f;
    --accent-soft: rgba(16, 163, 127, 0.14);
}

html, body, [class*="css"] {
    font-family: 'Inter', system-ui, -apple-system, BlinkMacSystemFont, sans-serif;
    scroll-behavior: smooth;
}

[data-testid="stAppViewContainer"] {
    background:
        radial-gradient(circle at 22% 10%, rgba(16, 163, 127, 0.16), transparent 22rem),
        radial-gradient(circle at 86% 2%, rgba(83, 111, 255, 0.11), transparent 24rem),
        linear-gradient(180deg, #0c0f14 0%, #11161d 52%, #0c0f14 100%);
    color: var(--text);
}

[data-testid="stHeader"] {
    background: transparent;
}

.main .block-container {
    max-width: 880px;
    padding: 2rem 1rem 8rem;
}

#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] {
    visibility: hidden;
}

.welcome {
    margin: 6vh auto 1.45rem;
    text-align: center;
    animation: floatIn 480ms ease both;
}

.welcome h1,
.welcome p {
    font-family: 'Inter', system-ui, -apple-system, BlinkMacSystemFont, sans-serif;
    font-size: clamp(2.35rem, 5.3vw, 4.2rem);
    line-height: 1.08;
    letter-spacing: 0;
    margin: 0;
    font-weight: 800;
}

.welcome h1 {
    color: var(--text);
}

.welcome p {
    color: rgba(244, 246, 251, 0.76);
    margin-top: 0.22rem;
}

.st-key-context_dock {
    position: fixed;
    left: 50%;
    bottom: 1.38rem;
    transform: translateX(-50%);
    width: min(880px, calc(100vw - 2rem));
    z-index: 1001;
    pointer-events: none;
    animation: floatIn 620ms ease both;
}

.st-key-context_dock [data-testid="stPopover"] {
    width: 2.8rem;
    pointer-events: auto;
}

.st-key-context_dock [data-testid="stPopover"] > button {
    width: 2.55rem;
    height: 2.55rem;
    min-height: 2.55rem;
    border-radius: 999px;
    margin-left: 0.58rem;
    border: 1px solid var(--line);
    background: rgba(255, 255, 255, 0.075);
    color: var(--text);
    font-size: 1.45rem;
    line-height: 1;
    box-shadow: 0 10px 28px rgba(0, 0, 0, 0.22);
    transition: transform 160ms ease, border-color 160ms ease, background 160ms ease;
}

.st-key-context_dock [data-testid="stPopover"] > button:hover {
    transform: translateY(-1px) scale(1.03);
    border-color: rgba(16, 163, 127, 0.72);
    background: rgba(16, 163, 127, 0.16);
}

[data-testid="stPopoverBody"] {
    background: rgba(20, 24, 31, 0.96);
    border: 1px solid var(--line);
    border-radius: 18px;
    backdrop-filter: blur(24px);
    box-shadow: 0 24px 72px rgba(0, 0, 0, 0.34);
    padding: 0.85rem;
}

.attachment-title {
    color: var(--text);
    font-weight: 700;
    font-size: 0.92rem;
    margin: 0.1rem 0 0.55rem;
}

.attachment-caption {
    color: var(--muted);
    font-size: 0.82rem;
    margin: 0.4rem 0 0.2rem;
}

[data-testid="stFileUploader"] {
    background: rgba(255, 255, 255, 0.04);
    border: 1px dashed rgba(255, 255, 255, 0.18);
    border-radius: 14px;
    padding: 0.45rem;
    transition: border-color 180ms ease, background 180ms ease, transform 180ms ease;
}

[data-testid="stFileUploader"]:hover {
    border-color: rgba(16, 163, 127, 0.78);
    background: var(--accent-soft);
    transform: translateY(-1px);
}

[data-testid="stFileUploader"] small,
[data-testid="stFileUploader"] span {
    color: var(--muted) !important;
}

[data-testid="stTextInput"] input {
    border-radius: 14px;
    border: 1px solid var(--line);
    background: rgba(255, 255, 255, 0.055);
    color: var(--text);
    min-height: 2.72rem;
    transition: border-color 160ms ease, box-shadow 160ms ease, background 160ms ease;
}

[data-testid="stTextInput"] input:focus {
    border-color: rgba(16, 163, 127, 0.86);
    box-shadow: 0 0 0 4px rgba(16, 163, 127, 0.13);
    background: rgba(255, 255, 255, 0.075);
}

.source-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
    margin: 0.9rem 0 1.1rem;
}

.source-pill {
    display: inline-flex;
    align-items: center;
    max-width: 100%;
    padding: 0.4rem 0.62rem;
    border-radius: 999px;
    color: #dff8f2;
    background: rgba(16, 163, 127, 0.13);
    border: 1px solid rgba(16, 163, 127, 0.27);
    font-size: 0.84rem;
    overflow-wrap: anywhere;
}

.quiet-note {
    color: var(--muted);
    font-size: 0.86rem;
    margin: 0.9rem 0 1.1rem;
}

.stChatMessage {
    background: transparent;
    border: 0;
    box-shadow: none;
    padding: 0;
    margin: 0.78rem 0;
    animation: messageIn 240ms ease both;
}

[data-testid="stChatMessageAvatar"] {
    display: none;
}

[data-testid="stChatMessageContent"] {
    color: var(--text);
    width: 100%;
}

[data-testid="stChatMessageContent"] p {
    line-height: 1.64;
}

.bubble-marker {
    display: none;
}

.stChatMessage:has(.user-bubble) [data-testid="stChatMessageContent"] {
    margin-left: auto;
    width: fit-content;
    max-width: min(72%, 680px);
    padding: 0.82rem 1rem;
    border-radius: 20px 20px 6px 20px;
    background: linear-gradient(135deg, rgba(16, 163, 127, 0.94), rgba(13, 135, 107, 0.94));
    color: white;
    box-shadow: 0 14px 36px rgba(16, 163, 127, 0.18);
}

.stChatMessage:has(.assistant-bubble) [data-testid="stChatMessageContent"] {
    margin-right: auto;
    width: fit-content;
    max-width: min(78%, 720px);
    padding: 0.9rem 1.05rem;
    border: 1px solid var(--line);
    border-radius: 20px 20px 20px 6px;
    background: rgba(255, 255, 255, 0.055);
    backdrop-filter: blur(18px);
    box-shadow: 0 14px 34px rgba(0, 0, 0, 0.14);
}

[data-testid="stChatInput"] {
    width: min(880px, calc(100vw - 2rem));
    left: 50%;
    transform: translateX(-50%);
    border-top: 1px solid var(--line);
    background: rgba(12, 15, 20, 0.84);
    backdrop-filter: blur(22px);
    padding: 0.85rem 0 1rem;
}

[data-testid="stChatInput"] textarea {
    border-radius: 18px !important;
    border: 1px solid var(--line) !important;
    background: rgba(255, 255, 255, 0.075) !important;
    color: var(--text) !important;
    min-height: 3.15rem !important;
    padding-left: 3.8rem !important;
    transition: border-color 160ms ease, box-shadow 160ms ease, background 160ms ease;
}

[data-testid="stChatInput"] textarea:focus {
    border-color: rgba(16, 163, 127, 0.9) !important;
    box-shadow: 0 0 0 4px rgba(16, 163, 127, 0.14) !important;
    background: rgba(255, 255, 255, 0.09) !important;
}

.typing {
    display: inline-flex;
    align-items: center;
    gap: 0.32rem;
    color: var(--muted);
    font-size: 0.95rem;
}

.typing span {
    width: 0.42rem;
    height: 0.42rem;
    border-radius: 50%;
    background: var(--accent);
    animation: pulse 1.1s infinite ease-in-out;
}

.typing span:nth-child(2) {
    animation-delay: 120ms;
}

.typing span:nth-child(3) {
    animation-delay: 240ms;
}

@keyframes floatIn {
    from {
        opacity: 0;
        transform: translateY(14px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

@keyframes messageIn {
    from {
        opacity: 0;
        transform: translateY(8px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

@keyframes pulse {
    0%, 80%, 100% {
        opacity: 0.35;
        transform: translateY(0);
    }
    40% {
        opacity: 1;
        transform: translateY(-4px);
    }
}

@media (max-width: 700px) {
    .main .block-container {
        padding-left: 0.75rem;
        padding-right: 0.75rem;
        padding-bottom: 8rem;
    }

    .welcome {
        margin-top: 3.4vh;
    }

    .st-key-context_dock {
        bottom: 1.3rem;
    }

    .stChatMessage:has(.user-bubble) [data-testid="stChatMessageContent"],
    .stChatMessage:has(.assistant-bubble) [data-testid="stChatMessageContent"] {
        max-width: 88%;
    }
}
</style>
""",
    unsafe_allow_html=True,
)


def init_state():
    defaults = {
        "vectorstore": None,
        "messages": [],
        "source_names": [],
        "last_context_signature": None,
        "youtube_url": "",
        "memory": ConversationBufferMemory(return_messages=False),
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def context_signature(uploaded_file, youtube_url):
    file_part = None
    if uploaded_file is not None:
        file_part = (uploaded_file.name, uploaded_file.size)

    link_part = youtube_url.strip() if youtube_url else ""
    return file_part, link_part


def sync_context(uploaded_file, youtube_url):
    signature = context_signature(uploaded_file, youtube_url)

    if signature == st.session_state.last_context_signature:
        return

    if uploaded_file is None and not youtube_url.strip():
        st.session_state.vectorstore = None
        st.session_state.source_names = []
        st.session_state.last_context_signature = signature
        return

    with st.spinner("Preparing context..."):
        vectorstore, stats = process_context(
            uploaded_files=[uploaded_file] if uploaded_file is not None else None,
            youtube_url=youtube_url,
        )

    st.session_state.vectorstore = vectorstore
    st.session_state.source_names = stats["files"]
    st.session_state.last_context_signature = signature


def render_sources():
    if not st.session_state.source_names:
        st.markdown(
            '<div class="quiet-note">Chat freely, or add optional context.</div>',
            unsafe_allow_html=True,
        )
        return

    pills = "".join(
        f'<span class="source-pill">{escape(source)}</span>'
        for source in st.session_state.source_names
    )
    st.markdown(f'<div class="source-row">{pills}</div>', unsafe_allow_html=True)


def render_message(role, content):
    marker = "user-bubble" if role == "user" else "assistant-bubble"

    with st.chat_message(role, avatar=None):
        st.markdown(
            f'<span class="bubble-marker {marker}"></span>',
            unsafe_allow_html=True,
        )
        st.markdown(content)


init_state()


st.markdown(
    """
<div class="welcome">
    <h1>Hello Shashank</h1>
    <p>Ready to dive in.</p>
</div>
""",
    unsafe_allow_html=True,
)


with st.container(key="context_dock"):
    with st.popover("+"):
        st.markdown('<div class="attachment-title">Upload File</div>', unsafe_allow_html=True)
        uploaded_file = st.file_uploader(
            "Upload a PDF, DOCX, or TXT file",
            type=["pdf", "docx", "txt"],
            label_visibility="collapsed",
        )

        st.markdown(
            '<div class="attachment-caption">PDF, DOCX, or TXT</div>',
            unsafe_allow_html=True,
        )
        st.markdown('<div class="attachment-title">Add YouTube Link</div>', unsafe_allow_html=True)

        with st.form("youtube_link_form", clear_on_submit=False):
            youtube_input = st.text_input(
                "Paste a YouTube link",
                placeholder="https://www.youtube.com/watch?v=...",
                label_visibility="collapsed",
                key="youtube_input",
            )
            submitted = st.form_submit_button("Add YouTube Link", use_container_width=True)

        if submitted and youtube_input.strip():
            st.session_state.youtube_url = youtube_input.strip()
            st.rerun()

youtube_url = st.session_state.youtube_url

try:
    sync_context(uploaded_file, youtube_url)
except Exception as exc:
    st.error(f"I could not prepare that context. {exc}")

render_sources()


for message in st.session_state.messages:
    render_message(message["role"], message["content"])


question = st.chat_input("Message Shashank AI...")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    render_message("user", question)

    chat_history = st.session_state.memory.load_memory_variables({}).get("history", "")

    with st.chat_message("assistant", avatar=None):
        st.markdown(
            '<span class="bubble-marker assistant-bubble"></span>',
            unsafe_allow_html=True,
        )
        typing_placeholder = st.empty()
        typing_placeholder.markdown(
            '<div class="typing"><span></span><span></span><span></span></div>',
            unsafe_allow_html=True,
        )
        time.sleep(0.2)
        typing_placeholder.empty()

        response_placeholder = st.empty()
        response = ""

        for token in stream_answer(
            st.session_state.vectorstore,
            question,
            chat_history=chat_history,
        ):
            response += token
            response_placeholder.markdown(response + " |")

        response_placeholder.markdown(response)

    st.session_state.messages.append({"role": "assistant", "content": response})
    st.session_state.memory.save_context({"input": question}, {"output": response})
