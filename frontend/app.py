
import streamlit as st
import requests


# =====================================
# Page Configuration
# =====================================

st.set_page_config(
    page_title="EduMate AI",
    page_icon="🎓",
    layout="centered"
)


# =====================================
# Arabic RTL Styling
# =====================================

st.markdown("""
<style>

[data-testid="stChatMessage"] {
    direction: rtl;
}

[data-testid="stChatMessageContent"] {
    direction: rtl;
    text-align: right;
    line-height: 2;
}

[data-testid="stChatMessageContent"] p,
[data-testid="stChatMessageContent"] li,
[data-testid="stChatMessageContent"] h1,
[data-testid="stChatMessageContent"] h2,
[data-testid="stChatMessageContent"] h3 {
    direction: rtl;
    unicode-bidi: plaintext;
    text-align: right;
    line-height: 2;
}

[data-testid="stChatMessageContent"] code {
    direction: ltr;
    unicode-bidi: isolate;
    display: inline-block;
}

[data-testid="stSidebar"] {
    direction: rtl;
    text-align: right;
}

</style>
""", unsafe_allow_html=True)


# =====================================
# Backend Configuration
# =====================================

API_URL = "http://127.0.0.1:8000"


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


# =====================================
# Sidebar
# =====================================

st.sidebar.title("🎓 EduMate AI")

if st.sidebar.button("➕ New Chat", use_container_width=True):
    st.session_state.messages = []
    st.rerun()

st.sidebar.divider()

st.sidebar.subheader("📚 اختيار المادة")

course = st.sidebar.selectbox(
    "المادة الدراسية",
    [
        "Artificial Intelligence",
        "Database Systems",
        "Digital Control",
        "Microprocessor Design and Architecture",
        "Quality Control",
        "Signals and Systems"
    ],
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
# Main Chat Interface
# =====================================

st.title("🎓 EduMate AI")

st.caption("Your personal AI university learning assistant.")

st.divider()

st.subheader(f"المادة الحالية: {course}")


# =====================================
# Display Chat History
# =====================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# =====================================
# Chat Input
# =====================================

question = st.chat_input("اسأل EduMate عن محاضراتك...")


if question:

    # Display and save current user message.
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    # Get previous conversation WITHOUT current question.
    conversation_history = st.session_state.messages[:-1][-10:]

    # Generate assistant response.
    with st.chat_message("assistant"):

        try:

            payload = {
                "question": question,
                "course": course,
                "history": conversation_history,
                "n_results": 3
            }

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

            st.error(f"Backend connection error: {error}")
