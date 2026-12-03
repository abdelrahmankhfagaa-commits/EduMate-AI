
import streamlit as st
import requests
from urllib.parse import quote


# =====================================
# Page Configuration
# =====================================

st.set_page_config(
    page_title="EduMate AI",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================
# Backend Configuration
# =====================================

API_URL = "http://127.0.0.1:8000"

COURSES = [
    "Artificial Intelligence",
    "Database Systems",
    "Digital Control",
    "Microprocessor Design and Architecture",
    "Quality Control",
    "Signals and Systems"
]

SOURCE_TYPES = {
    "lecture": "Lectures",
    "section": "Sections",
    "reference": "References"
}


# =====================================
# Premium Black Theme
# =====================================

st.markdown("""
<style>

/* =================================
   GLOBAL THEME
================================= */

:root {
    --bg-main: #101010;
    --bg-sidebar: #151515;
    --bg-card: #1b1b1b;
    --bg-elevated: #222222;
    --border: #303030;
    --border-soft: #272727;
    --text-main: #f2f2f2;
    --text-secondary: #b0b0b0;
    --text-muted: #858585;
    --accent: #d6d6d6;
}

.stApp,
[data-testid="stAppViewContainer"] {
    background: var(--bg-main);
    color: var(--text-main);
}

[data-testid="stHeader"] {
    background: rgba(16, 16, 16, 0.96);
}

.block-container {
    max-width: 1120px;
    padding-top: 2.2rem;
    padding-bottom: 7rem;
}

html, body, [class*="css"] {
    font-family: "Segoe UI", Tahoma, sans-serif;
}

.stApp p,
.stApp label,
.stApp li {
    color: var(--text-secondary);
}

h1, h2, h3, h4 {
    color: var(--text-main) !important;
}


/* =================================
   SUBTLE ANIMATIONS
================================= */

@keyframes fadeUp {
    from {
        opacity: 0;
        transform: translateY(9px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

@keyframes softGlow {
    0%, 100% {
        box-shadow: 0 0 0 rgba(255, 255, 255, 0);
    }
    50% {
        box-shadow: 0 0 18px rgba(255, 255, 255, 0.035);
    }
}

.hero-card,
.course-card,
.welcome-card,
[data-testid="stChatMessage"] {
    animation: fadeUp 0.45s ease both;
}


/* =================================
   SIDEBAR
================================= */

[data-testid="stSidebar"] {
    background: var(--bg-sidebar);
    border-right: 1px solid var(--border-soft);
}

[data-testid="stSidebar"] > div:first-child {
    background: var(--bg-sidebar);
    padding: 1.5rem 1rem;
}

[data-testid="stSidebar"] * {
    color: var(--text-secondary);
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: var(--text-main) !important;
}

[data-testid="stSidebar"] hr {
    border-color: var(--border);
}

.sidebar-brand {
    text-align: center;
    padding: 12px 5px 18px;
}

.sidebar-brand-name {
    color: #f4f4f4;
    font-size: 25px;
    font-weight: 800;
    letter-spacing: -0.7px;
}

.sidebar-brand-caption {
    color: #858585;
    font-size: 12px;
    margin-top: 6px;
}


/* =================================
   MAIN HEADER
================================= */

.hero-card {
    position: relative;
    overflow: hidden;
    background: linear-gradient(
        135deg,
        #202020 0%,
        #181818 55%,
        #151515 100%
    );
    border: 1px solid #353535;
    border-radius: 19px;
    padding: 28px 30px;
    margin-bottom: 27px;
    box-shadow: 0 12px 35px rgba(0, 0, 0, 0.22);
    transition: border-color 0.25s ease,
                transform 0.25s ease;
}

.hero-card:hover {
    border-color: #555555;
    transform: translateY(-2px);
}

.hero-title {
    color: #f5f5f5;
    font-size: 33px;
    font-weight: 800;
    letter-spacing: -0.8px;
    margin: 0;
}

.hero-subtitle {
    color: #999999;
    font-size: 14px;
    margin-top: 9px;
}


/* =================================
   COURSE CARD
================================= */

.course-card {
    background: linear-gradient(135deg, #202020, #191919);
    border: 1px solid #353535;
    border-left: 3px solid #bdbdbd;
    border-radius: 14px;
    padding: 17px 21px;
    margin: 8px 0 14px;
    transition: all 0.25s ease;
}

.course-card:hover {
    border-color: #555555;
    background: #222222;
    transform: translateY(-2px);
}

.course-label {
    color: #929292;
    font-size: 13px;
    margin-bottom: 6px;
}

.course-name {
    color: #f1f1f1;
    font-size: 21px;
    font-weight: 750;
    direction: ltr;
    text-align: left;
    unicode-bidi: isolate;
}


/* =================================
   BUTTONS
================================= */

.stButton > button {
    background: #292929 !important;
    color: #f2f2f2 !important;
    border: 1px solid #414141 !important;
    border-radius: 10px !important;
    min-height: 42px;
    font-weight: 600;
    transition: all 0.22s ease;
}

.stButton > button:hover {
    background: #383838 !important;
    border-color: #777777 !important;
    color: #ffffff !important;
    transform: translateY(-1px);
    box-shadow: 0 5px 15px rgba(0, 0, 0, 0.22);
}

.stButton > button:active {
    transform: scale(0.98);
}


/* =================================
   SELECTBOXES
================================= */

[data-baseweb="select"] > div {
    background: #202020 !important;
    border: 1px solid #3b3b3b !important;
    border-radius: 9px !important;
    color: #eeeeee !important;
    transition: border-color 0.2s ease;
}

[data-baseweb="select"] > div:hover {
    border-color: #777777 !important;
}

[data-baseweb="select"] input {
    color: #eeeeee !important;
}

[data-baseweb="popover"],
[data-baseweb="menu"] {
    background: #202020 !important;
    border: 1px solid #414141 !important;
}

[role="option"] {
    background: #202020 !important;
    color: #eeeeee !important;
}

[role="option"]:hover {
    background: #353535 !important;
}


/* =================================
   RADIO BUTTONS
================================= */

[data-testid="stRadio"] label {
    color: #c9c9c9 !important;
}

[data-testid="stRadio"] [data-testid="stMarkdownContainer"] p {
    color: #c9c9c9 !important;
}


/* =================================
   CHAT MESSAGES
================================= */

[data-testid="stChatMessage"] {
    direction: rtl;
    background: #1b1b1b;
    border: 1px solid #303030;
    border-radius: 15px;
    padding: 16px 19px;
    margin-bottom: 15px;
    box-shadow: 0 5px 18px rgba(0, 0, 0, 0.13);
    transition: border-color 0.2s ease,
                background 0.2s ease;
}

[data-testid="stChatMessage"]:hover {
    border-color: #484848;
}

[data-testid="stChatMessage"]:has(
    [data-testid="chatAvatarIcon-user"]
) {
    background: #202020;
    border-color: #3b3b3b;
}

[data-testid="stChatMessageContent"] {
    direction: rtl;
    text-align: right;
    line-height: 1.95;
    color: #e5e5e5 !important;
}

[data-testid="stChatMessageContent"] p,
[data-testid="stChatMessageContent"] li,
[data-testid="stChatMessageContent"] h1,
[data-testid="stChatMessageContent"] h2,
[data-testid="stChatMessageContent"] h3 {
    direction: rtl;
    unicode-bidi: plaintext;
    text-align: right;
    line-height: 1.95;
    color: #e5e5e5 !important;
}

[data-testid="stChatMessageContent"] strong {
    color: #ffffff !important;
}

[data-testid="stChatMessageContent"] code {
    direction: ltr;
    unicode-bidi: isolate;
    display: inline-block;
    color: #e0e0e0;
    background: #101010;
    border: 1px solid #333333;
    border-radius: 5px;
    padding: 2px 5px;
}

[data-testid="stChatMessageContent"] pre {
    direction: ltr;
    text-align: left;
    background: #101010 !important;
    border: 1px solid #353535;
    border-radius: 10px;
}

[data-testid="stChatMessageContent"] pre code {
    color: #dedede !important;
}


/* =================================
   CHAT INPUT
================================= */

[data-testid="stBottom"] {
    background: linear-gradient(
        180deg,
        rgba(16, 16, 16, 0),
        #101010 25%
    ) !important;
}

[data-testid="stBottom"] > div {
    background: #101010 !important;
}

[data-testid="stChatInput"] {
    background: #202020 !important;
    border: 1px solid #424242 !important;
    border-radius: 15px !important;
    box-shadow: 0 6px 25px rgba(0, 0, 0, 0.25);
    transition: border-color 0.2s ease,
                box-shadow 0.2s ease;
}

[data-testid="stChatInput"]:focus-within {
    border-color: #888888 !important;
    box-shadow: 0 0 0 2px rgba(200, 200, 200, 0.07);
}

[data-testid="stChatInput"] > div {
    background: #202020 !important;
    border: none !important;
    border-radius: 15px !important;
}

[data-testid="stChatInput"] textarea {
    background: transparent !important;
    color: #f2f2f2 !important;
    direction: rtl;
    text-align: right;
}

[data-testid="stChatInput"] textarea::placeholder {
    color: #858585 !important;
}

[data-testid="stChatInput"] button {
    background: #383838 !important;
    color: #ffffff !important;
    border-radius: 9px !important;
}

[data-testid="stChatInput"] button:hover {
    background: #505050 !important;
}


/* =================================
   WELCOME CARD
================================= */

.welcome-card {
    background: linear-gradient(135deg, #202020, #191919);
    border: 1px solid #353535;
    border-radius: 15px;
    padding: 22px 24px;
    margin: 15px 0 22px;
    transition: border-color 0.25s ease;
}

.welcome-card:hover {
    border-color: #555555;
}

.welcome-title {
    color: #f1f1f1;
    font-size: 18px;
    font-weight: 750;
    margin-bottom: 9px;
}

.welcome-text {
    color: #a5a5a5;
    font-size: 14px;
    line-height: 1.9;
}


/* =================================
   CAPTIONS / DIVIDERS
================================= */

.stCaption,
[data-testid="stCaptionContainer"] {
    color: #888888 !important;
}

hr {
    border-color: #303030 !important;
}


/* =================================
   ALERTS / SPINNER
================================= */

[data-testid="stAlert"] {
    background: #202020;
    border: 1px solid #3b3b3b;
    border-radius: 11px;
    color: #e5e5e5;
}

.stSpinner > div {
    border-top-color: #d0d0d0 !important;
}


/* =================================
   SCROLLBAR
================================= */

::-webkit-scrollbar {
    width: 7px;
}

::-webkit-scrollbar-track {
    background: #101010;
}

::-webkit-scrollbar-thumb {
    background: #414141;
    border-radius: 10px;
}

::-webkit-scrollbar-thumb:hover {
    background: #666666;
}


/* =================================
   RESPONSIVE
================================= */

@media (max-width: 768px) {
    .block-container {
        padding: 1.2rem 1rem 6rem;
    }

    .hero-card {
        padding: 21px;
    }

    .hero-title {
        font-size: 27px;
    }

    .course-name {
        font-size: 18px;
    }
}

</style>
""", unsafe_allow_html=True)


# =====================================
# Session State
# =====================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "course" not in st.session_state:
    st.session_state.course = "Artificial Intelligence"

if "active_course" not in st.session_state:
    st.session_state.active_course = st.session_state.course

if "course_changed" not in st.session_state:
    st.session_state.course_changed = False

if "course_sources" not in st.session_state:
    st.session_state.course_sources = {}


# =====================================
# Sidebar
# =====================================

st.sidebar.markdown("""
<div class="sidebar-brand">
    <div class="sidebar-brand-name">🎓 EduMate AI</div>
    <div class="sidebar-brand-caption">
        Your university learning companion
    </div>
</div>
""", unsafe_allow_html=True)

st.sidebar.divider()

if st.sidebar.button(
    "＋  محادثة جديدة",
    use_container_width=True
):
    st.session_state.messages = []
    st.rerun()

st.sidebar.markdown("### 📚 اختيار المادة")

course = st.sidebar.selectbox(
    "المادة الدراسية",
    COURSES,
    key="course"
)


# =====================================
# Detect Course Change
# =====================================

if course != st.session_state.active_course:
    st.session_state.messages = []
    st.session_state.active_course = course
    st.session_state.course_changed = True

if st.session_state.course_changed:
    st.info("تم تغيير المادة وبدأت محادثة جديدة.")
    st.session_state.course_changed = False


# =====================================
# Fetch Course Catalog
# =====================================

if course not in st.session_state.course_sources:
    try:
        catalog_response = requests.get(
            f"{API_URL}/courses/{quote(course, safe='')}/sources",
            timeout=15
        )

        catalog_response.raise_for_status()
        catalog_data = catalog_response.json()

        st.session_state.course_sources[course] = (
            catalog_data.get("sources", {})
        )

    except requests.RequestException as error:
        st.session_state.course_sources[course] = None

        st.sidebar.warning(
            f"تعذر تحميل محتويات المادة: {error}"
        )

sources = st.session_state.course_sources.get(course)


# =====================================
# Content Selection
# =====================================

st.sidebar.divider()
st.sidebar.markdown("### 📖 محتوى المادة")

content_scope = st.sidebar.radio(
    "نطاق البحث",
    [
        "كل محتويات المادة",
        "اختيار ملف محدد"
    ],
    key=f"content_scope_{course}"
)

selected_source_type = None
selected_source_name = None

if sources is None:
    st.sidebar.info(
        "قائمة المحتويات غير متاحة حاليًا."
    )

elif content_scope == "اختيار ملف محدد":

    available_types = [
        source_type
        for source_type in SOURCE_TYPES
        if sources.get(source_type)
    ]

    if available_types:

        selected_source_type = st.sidebar.selectbox(
            "نوع المحتوى",
            available_types,
            format_func=lambda value: SOURCE_TYPES[value],
            key=f"source_type_{course}"
        )

        available_files = sources.get(
            selected_source_type, []
        )

        if available_files:
            selected_source_name = st.sidebar.selectbox(
                "اختر الملف",
                available_files,
                format_func=lambda path: path.split("/")[-1],
                key=f"source_file_{course}_{selected_source_type}"
            )

    else:
        st.sidebar.info(
            "لا توجد ملفات مفهرسة لهذه المادة."
        )


# =====================================
# Main Header
# =====================================

st.markdown("""
<div class="hero-card">
    <div class="hero-title">🎓 EduMate AI</div>
    <div class="hero-subtitle">
        Your personal AI-powered university learning assistant
    </div>
</div>
""", unsafe_allow_html=True)


# =====================================
# Current Course
# =====================================

st.markdown(
    f"""
    <div class="course-card">
        <div class="course-label">المادة الحالية</div>
        <div class="course-name">{course}</div>
    </div>
    """,
    unsafe_allow_html=True
)


# =====================================
# Selected Content Indicator
# =====================================

if selected_source_name:
    selected_filename = selected_source_name.split("/")[-1]
    st.caption(f"📄 المصدر المحدد: {selected_filename}")
else:
    st.caption("📚 نطاق البحث: كل محتويات المادة")

st.divider()


# =====================================
# Welcome Message
# =====================================

if not st.session_state.messages:
    st.markdown("""
    <div class="welcome-card">
        <div class="welcome-title">
            أهلاً بيك في EduMate AI 👋
        </div>
        <div class="welcome-text">
            اسأل عن محاضراتك، اطلب شرح المفاهيم الصعبة،
            أو اختبر فهمك للمادة. أنا هنا أساعدك تتعلم بشكل أفضل.
        </div>
    </div>
    """, unsafe_allow_html=True)


# =====================================
# Display Chat History
# =====================================

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# =====================================
# Chat Input
# =====================================

question = st.chat_input(
    "اكتب سؤالك هنا واسأل عن محاضراتك..."
)

if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    conversation_history = (
        st.session_state.messages[:-1][-10:]
    )

    with st.chat_message("assistant"):

        try:
            payload = {
                "question": question,
                "course": course,
                "history": conversation_history,
                "n_results": 3
            }

            if selected_source_name:
                payload["source_type"] = selected_source_type
                payload["source_name"] = selected_source_name

            with requests.post(
                f"{API_URL}/chat/stream",
                json=payload,
                stream=True,
                timeout=(10, 180)
            ) as response:

                response.raise_for_status()

                answer = st.write_stream(
                    response.iter_content(
                        chunk_size=128,
                        decode_unicode=True
                    )
                )

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer
            })

        except requests.RequestException as error:
            st.error(
                f"Backend connection error: {error}"
            )
