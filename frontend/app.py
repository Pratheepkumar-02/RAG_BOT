
import streamlit as st
from datetime import datetime

from api_client import (
    check_backend,
    upload_document,
    ask_jarvis,
    crawl_website
)


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="BOT AI Workspace",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==================================================
# SESSION STATE
# ==================================================

defaults = {
    "messages": [],
    "documents": [],
    "recent_chats": [],
    "page": "Chat",
    "chat_title": "New Conversation",
    "top_k": 3
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ==================================================
# CUSTOM CSS
# ==================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --background: #0b101b;
    --sidebar: #101827;
    --panel: #172338;
    --border: #2b405a;
    --text: #dce6f2;
    --muted: #9aadc4;
    --heading: #f0c987;
    --accent: #69baff;
    --success: #5ee0ad;
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: var(--background);
    color: var(--text);
}

header[data-testid="stHeader"] {
    background: var(--background);
}

#MainMenu, footer {
    visibility: hidden;
}

.block-container {
    padding-top: 0.8rem;
    padding-bottom: 1rem;
    max-width: 1500px;
}

/* GENERAL TEXT */

.stApp p,
.stApp li,
.stApp label,
.stApp small {
    color: var(--text);
}

.stApp h1,
.stApp h2,
.stApp h3,
.stApp h4,
.stApp h5 {
    color: var(--heading) !important;
}

[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] p {
    color: var(--muted) !important;
}

/* SIDEBAR */

section[data-testid="stSidebar"] {
    background: var(--sidebar);
    border-right: 1px solid #253248;
}

section[data-testid="stSidebar"] > div {
    padding-top: 1rem;
}

section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] span {
    color: #c5d3e5;
}

section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
    color: var(--heading) !important;
}

/* BRAND */

.brand {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 8px 3px 24px 3px;
}

.brand-icon {
    width: 43px;
    height: 43px;
    border-radius: 12px;
    background: linear-gradient(135deg, #3478f6, #19b8e8);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 24px;
    color: white !important;
}

.brand-name {
    color: #f4f7fc !important;
    font-size: 22px;
    font-weight: 800;
}

.brand-subtitle {
    color: #9aadc4 !important;
    font-size: 11px;
}

/* SIDEBAR CARDS */

.sidebar-heading {
    color: #9aadc4 !important;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1px;
    margin-top: 20px;
    margin-bottom: 10px;
}

.sidebar-card {
    background: #172338;
    border: 1px solid #2c405b;
    border-radius: 12px;
    padding: 13px;
    margin-bottom: 12px;
    color: #e1eaf5 !important;
}

.document-item {
    border-bottom: 1px solid #253248;
    padding: 10px 4px;
    color: #d8e2f0 !important;
    font-size: 12px;
    overflow-wrap: anywhere;
}

.document-meta {
    color: #9aadc4 !important;
    font-size: 10px;
    margin-top: 5px;
}

.indexed {
    color: #5ee0ad !important;
    font-weight: 600;
}

/* HEADER */

.topbar {
    min-height: 62px;
    border-bottom: 1px solid #253248;
    display: flex;
    align-items: center;
    padding: 5px 4px 14px 4px;
    margin-bottom: 25px;
}

.topbar-title {
    color: #f0f4fa !important;
    font-size: 20px;
    font-weight: 700;
}

.topbar-subtitle {
    color: #8dc7ff !important;
    font-size: 11px;
    background: #142a45;
    border: 1px solid #24466d;
    border-radius: 20px;
    padding: 4px 10px;
    display: inline-block;
    margin-top: 6px;
}

.online {
    color: #5ee0ad !important;
}

.offline {
    color: #ff9292 !important;
}

/* WELCOME */

.welcome {
    text-align: center;
    padding-top: 110px;
    padding-bottom: 30px;
}

.welcome-icon {
    font-size: 58px;
    margin-bottom: 15px;
    color: #69baff !important;
}

.welcome-title {
    font-size: 31px;
    font-weight: 700;
    color: #f0c987 !important;
}

.welcome-description {
    color: #a9bad0 !important;
    font-size: 14px;
    margin-top: 10px;
}

/* CHAT MESSAGES */

div[data-testid="stChatMessage"] {
    background: #111e30;
    border: 1px solid #293b54;
    border-radius: 14px;
    padding: 14px;
    margin-bottom: 12px;
}

div[data-testid="stChatMessage"] p,
div[data-testid="stChatMessage"] li,
div[data-testid="stChatMessage"] strong,
div[data-testid="stChatMessage"] em {
    color: #e2eaf5 !important;
    line-height: 1.7;
}

div[data-testid="stChatMessage"] h1,
div[data-testid="stChatMessage"] h2,
div[data-testid="stChatMessage"] h3 {
    color: #f0c987 !important;
}

/* SOURCE CITATIONS */

.source-chip {
    display: inline-block;
    background: #142b46;
    color: #83c4ff !important;
    border: 1px solid #315779;
    border-radius: 6px;
    padding: 5px 9px;
    font-size: 10px;
    margin: 3px 4px 3px 0;
}

.answer-status {
    color: #9aadc4 !important;
    font-size: 11px;
    margin-top: 10px;
}

/* CHAT PROMPT */

div[data-testid="stChatInput"] {
    background: #131f32 !important;
    border: 1px solid #385779 !important;
    border-radius: 18px !important;
    padding: 8px 12px !important;
    box-shadow: 0 5px 25px rgba(0, 0, 0, 0.25);
    transition: all 0.2s ease;
}

div[data-testid="stChatInput"]:focus-within {
    border: 1px solid #38bdf8 !important;
    box-shadow: 0 0 15px rgba(56, 189, 248, 0.15);
}

div[data-testid="stChatInput"] textarea {
    background: transparent !important;
    color: #b8cce2 !important;
    -webkit-text-fill-color: #b8cce2 !important;
    caret-color: #38bdf8 !important;
    font-size: 15px !important;
    padding: 12px !important;
    min-height: 55px !important;
}

div[data-testid="stChatInput"] textarea::placeholder {
    color: #7894b2 !important;
    -webkit-text-fill-color: #7894b2 !important;
    opacity: 1 !important;
}

div[data-testid="stChatInput"] button {
    background: linear-gradient(135deg, #2478ed, #16b8df) !important;
    border-radius: 11px !important;
    border: none !important;
}

div[data-testid="stChatInput"] button svg {
    color: #ffffff !important;
    fill: #ffffff !important;
}

/* GENERAL INPUTS */

.stTextInput label,
.stTextArea label,
.stSelectbox label,
.stSlider label,
.stRadio label,
.stFileUploader label {
    color: #c8d8ec !important;
}

.stTextInput input,
.stTextArea textarea {
    background: #172338 !important;
    color: #b8cce2 !important;
    -webkit-text-fill-color: #b8cce2 !important;
    caret-color: #38bdf8;
    border: 1px solid #334760 !important;
    border-radius: 10px !important;
}

.stTextInput input::placeholder,
.stTextArea textarea::placeholder {
    color: #7894b2 !important;
    -webkit-text-fill-color: #7894b2 !important;
    opacity: 1 !important;
}

/* DOCUMENT UPLOADER */

div[data-testid="stFileUploader"] {
    background: #14243a !important;
    border: 1px dashed #4385b8 !important;
    border-radius: 15px !important;
    padding: 14px !important;
}

div[data-testid="stFileUploader"] section {
    background: transparent !important;
}

div[data-testid="stFileUploader"] button {
    background: #234c78 !important;
    color: #ffffff !important;
    border: 1px solid #4385b8 !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
}

div[data-testid="stFileUploader"] button:hover {
    background: #286bb0 !important;
    border-color: #59c8f5 !important;
}

div[data-testid="stFileUploader"] p,
div[data-testid="stFileUploader"] span,
div[data-testid="stFileUploader"] small,
div[data-testid="stFileUploader"] label {
    color: #c7d8ed !important;
}

/* UPLOAD BUTTON */

section[data-testid="stSidebar"] .stButton > button {
    background: linear-gradient(100deg, #1769d2, #119cc5) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 10px !important;
    min-height: 43px !important;
    font-size: 13px !important;
    font-weight: 700 !important;
    box-shadow: 0 4px 15px rgba(20, 130, 220, 0.18);
}

section[data-testid="stSidebar"] .stButton > button:hover {
    background: linear-gradient(100deg, #2586f4, #20c4e8) !important;
    box-shadow: 0 4px 20px rgba(30, 170, 240, 0.3);
}

section[data-testid="stSidebar"] .stButton > button p {
    color: #ffffff !important;
}

/* OTHER BUTTONS */

.stButton > button {
    background: #17263b !important;
    color: #eaf4ff !important;
    border: 1px solid #30445f !important;
    border-radius: 9px !important;
    min-height: 38px;
    font-size: 12px;
    font-weight: 600;
}

.stButton > button:hover {
    background: #203a5a !important;
    border-color: #438bd9 !important;
}

/* RADIO NAVIGATION */

div[role="radiogroup"] label,
div[role="radiogroup"] label p {
    color: #dce6f2 !important;
}

/* SELECTBOX */

div[data-baseweb="select"] *,
div[data-baseweb="popover"] * {
    color: #dce6f2 !important;
}

div[data-baseweb="select"] > div {
    background: #172338 !important;
    border-color: #334760 !important;
}

/* METRICS */

div[data-testid="stMetric"] {
    background: #152238;
    border: 1px solid #2b405d;
    padding: 14px;
    border-radius: 11px;
}

div[data-testid="stMetricLabel"],
div[data-testid="stMetricLabel"] p {
    color: #a9bad0 !important;
}

div[data-testid="stMetricValue"] {
    color: #69baff !important;
}

/* EXPANDER */

div[data-testid="stExpander"] {
    background: #142136;
    border: 1px solid #2b405d;
    border-radius: 10px;
}

div[data-testid="stExpander"] summary,
div[data-testid="stExpander"] summary p {
    color: #dce6f2 !important;
}

/* FOOTER */

.footer {
    color: #8498b2 !important;
    text-align: center;
    font-size: 10px;
    padding: 15px 0;
}

hr {
    border-color: #253248;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# BACKEND STATUS
# ==================================================

backend_online = check_backend()


# ==================================================
# HELPER FUNCTIONS
# ==================================================

def add_document(name, source_type="Document"):

    existing = [
        item["name"]
        for item in st.session_state.documents
    ]

    if name not in existing:

        st.session_state.documents.append({
            "name": name,
            "type": source_type,
            "status": "Indexed"
        })


def save_recent_chat(question):

    title = question.strip()

    if len(title) > 35:
        title = title[:35] + "..."

    st.session_state.chat_title = title

    st.session_state.recent_chats.insert(
        0,
        {
            "title": title,
            "time": datetime.now().strftime("%I:%M %p")
        }
    )

    st.session_state.recent_chats = (
        st.session_state.recent_chats[:8]
    )


# ==================================================
# SIDEBAR
# ==================================================

with st.sidebar:

    st.markdown("""
    <div class="brand">
        <div class="brand-icon">✦</div>
        <div>
            <div class="brand-name">BOT</div>
            <div class="brand-subtitle">AI Workspace</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="sidebar-card">
        <b style="color:#f0c987;">🤖 BOT Assistant</b><br>
        <span style="color:#5ee0ad;font-size:11px;">
        ● Active</span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="sidebar-heading">WORKSPACE</div>',
        unsafe_allow_html=True
    )

    selected_page = st.radio(
        "Workspace",
        ["Chat", "Web Crawler"],
        key="navigation",
        label_visibility="collapsed"
    )

    st.session_state.page = selected_page

    st.divider()

    st.markdown(
        '<div class="sidebar-heading">KNOWLEDGE BASE</div>',
        unsafe_allow_html=True
    )

    st.caption(
        f"{len(st.session_state.documents)} indexed items"
    )

    uploaded_file = st.file_uploader(
        "Upload Documents",
        type=["pdf", "docx", "txt"],
        help="Maximum file size: 10 MB",
        key="sidebar_upload"
    )

    if uploaded_file:

        if st.button(
            "✦ Upload Document",
            use_container_width=True,
            disabled=not backend_online,
            key="upload_document_button"
        ):

            with st.spinner("Indexing document..."):

                try:

                    result = upload_document(uploaded_file)

                    add_document(
                        result.get(
                            "filename",
                            uploaded_file.name
                        )
                    )

                    st.success(
                        result.get(
                            "message",
                            "Document indexed successfully."
                        )
                    )

                    st.rerun()

                except Exception as error:

                    if "409" in str(error):
                        st.warning(
                            "This document is already indexed."
                        )
                    else:
                        st.error(str(error))

    for document in st.session_state.documents:

        st.markdown(
            f"""
            <div class="document-item">
                📄 {document["name"]}
                <div class="document-meta">
                    <span class="indexed">● Indexed</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    if not st.session_state.documents:

        st.caption(
            "Your uploaded documents will appear here."
        )

    st.divider()

    st.markdown(
        '<div class="sidebar-heading">RECENT CHATS</div>',
        unsafe_allow_html=True
    )

    if st.session_state.recent_chats:

        for chat in st.session_state.recent_chats:
            st.markdown(f"💬 {chat['title']}")

    else:

        st.caption(
            "Your recent conversations will appear here."
        )

    st.divider()

    if st.button(
        "＋ New Conversation",
        use_container_width=True
    ):

        st.session_state.messages = []
        st.session_state.chat_title = "New Conversation"
        st.session_state.page = "Chat"
        st.rerun()

    st.markdown(
        '<div class="footer">BOT AI Workspace</div>',
        unsafe_allow_html=True
    )


# ==================================================
# MAIN HEADER
# ==================================================

document_count = len(st.session_state.documents)

status_label = (
    '<span class="online">● BOT Active</span>'
    if backend_online
    else '<span class="offline">● BOT Offline</span>'
)

header_title = (
    st.session_state.chat_title
    if st.session_state.page == "Chat"
    else "Website Crawler"
)

st.markdown(
    f"""
    <div class="topbar">
        <div>
            <div class="topbar-title">{header_title}</div>
            <div class="topbar-subtitle">
                {status_label} &nbsp; • &nbsp;
                {document_count} Documents
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)


# ==================================================
# CHAT WORKSPACE
# ==================================================

if st.session_state.page == "Chat":

    if not st.session_state.messages:

        st.markdown("""
        <div class="welcome">
            <div class="welcome-icon">✦</div>
            <div class="welcome-title">
                How can I help you today?
            </div>
            <div class="welcome-description">
                Ask questions about your uploaded documents
                and explore your knowledge base.
            </div>
        </div>
        """, unsafe_allow_html=True)

    for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            if message["role"] == "assistant":

                sources = message.get("sources", [])

                if sources:

                    st.markdown("**Sources cited**")

                    for source in sources:

                        st.markdown(
                            f'<span class="source-chip">'
                            f'📄 {source}</span>',
                            unsafe_allow_html=True
                        )

                crag = message.get(
                    "crag_status",
                    "unknown"
                )

                self_rag = message.get(
                    "self_rag_status",
                    "unknown"
                )

                st.markdown(
                    f"""
                    <div class="answer-status">
                        Retrieval: {crag.replace("_", " ").title()}
                        &nbsp; • &nbsp;
                        Answer verification: {self_rag.title()}
                    </div>
                    """,
                    unsafe_allow_html=True
                )

    question = st.chat_input(
        "Message BOT... Ask anything about your documents"
    )

    if question:

        if not backend_online:

            st.error(
                "BOT is offline. Please start the backend."
            )

        else:

            if not st.session_state.messages:
                save_recent_chat(question)

            st.session_state.messages.append({
                "role": "user",
                "content": question
            })

            with st.chat_message("user"):
                st.markdown(question)

            with st.chat_message("assistant"):

                with st.spinner("BOT is thinking..."):

                    try:

                        result = ask_jarvis(
                            question,
                            st.session_state.top_k
                        )

                        answer = result.get(
                            "answer",
                            "I could not generate an answer."
                        )

                        sources = result.get("sources", [])

                        crag_status = result.get(
                            "crag_status",
                            "unknown"
                        )

                        self_rag_status = result.get(
                            "self_rag_status",
                            "unknown"
                        )

                        st.markdown(answer)

                        if sources:

                            st.markdown("**Sources cited**")

                            for source in sources:

                                st.markdown(
                                    f'<span class="source-chip">'
                                    f'📄 {source}</span>',
                                    unsafe_allow_html=True
                                )

                        st.markdown(
                            f"""
                            <div class="answer-status">
                                Retrieval:
                                {crag_status.replace("_", " ").title()}
                                &nbsp; • &nbsp;
                                Answer verification:
                                {self_rag_status.title()}
                            </div>
                            """,
                            unsafe_allow_html=True
                        )

                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": answer,
                            "sources": sources,
                            "crag_status": crag_status,
                            "self_rag_status": self_rag_status
                        })

                    except Exception as error:

                        error_message = str(error)

                        st.error(error_message)

                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": (
                                "Sorry, I encountered a problem: "
                                + error_message
                            ),
                            "sources": [],
                            "crag_status": "error",
                            "self_rag_status": "not_evaluated"
                        })


# ==================================================
# WEBSITE CRAWLER
# ==================================================

elif st.session_state.page == "Web Crawler":

    st.markdown("""
    <div style="padding:35px 10px 20px 10px;">
        <div style="font-size:28px;font-weight:700;color:#f0c987;">
            🌐 Add a Website
        </div>
        <div style="color:#a9bad0;font-size:13px;margin-top:8px;">
            Bring website information into your BOT knowledge base.
        </div>
    </div>
    """, unsafe_allow_html=True)

    with st.container(border=True):

        website_url = st.text_input(
            "Website URL",
            placeholder="https://www.pib.gov.in/"
        )

        max_pages = st.slider(
            "Maximum pages to crawl",
            min_value=1,
            max_value=10,
            value=5
        )

        st.caption(
            "The crawler supports eligible government websites."
        )

        if st.button(
            "🚀 Start Crawling",
            use_container_width=True,
            disabled=not backend_online
        ):

            if not website_url.strip():

                st.warning(
                    "Please enter a website URL."
                )

            else:

                with st.spinner(
                    "BOT is exploring the website..."
                ):

                    try:

                        result = crawl_website(
                            website_url,
                            max_pages
                        )

                        st.success(
                            result.get(
                                "message",
                                "Website indexed successfully."
                            )
                        )

                        col1, col2, col3 = st.columns(3)

                        col1.metric(
                            "Pages Crawled",
                            result.get("pages_crawled", 0)
                        )

                        col2.metric(
                            "Pages Processed",
                            result.get("pages_processed", 0)
                        )

                        col3.metric(
                            "Content Sections",
                            result.get("total_chunks", 0)
                        )

                        for page in result.get("pages", []):

                            page_url = page.get("url", "")

                            if page_url:
                                add_document(
                                    page_url,
                                    "Website"
                                )

                        st.markdown("### Crawled Pages")

                        for page in result.get("pages", []):

                            with st.expander(
                                page.get("title") or "Website page"
                            ):

                                st.write(
                                    "URL:",
                                    page.get("url")
                                )

                                st.write(
                                    "Content sections:",
                                    page.get("chunks_created", 0)
                                )

                    except Exception as error:

                        st.error(str(error))


# ==================================================
# FOOTER
# ==================================================

st.markdown("""
<div class="footer">
    BOT AI Workspace &nbsp; • &nbsp;
    Your knowledge. Your assistant.
</div>
""", unsafe_allow_html=True)
