import streamlit as st
import fitz  # PyMuPDF
from transformers import pipeline

# Load QA model
qa_model = pipeline("question-answering", model="deepset/roberta-base-squad2")

def extract_text_from_pdf(uploaded_file):
    doc = fitz.open(stream=uploaded_file.read(), filetype="pdf")
    return "".join([page.get_text() for page in doc])

def get_answer_from_text(context: str, question: str) -> str:
    try:
        result = qa_model(question=question, context=context)
        return result.get("answer", "I couldn't find an answer.")
    except Exception as e:
        return f"⚠️ Error: {e}"

def apply_custom_theme():
    st.markdown("""
        <style>
            [data-testid="stAppViewContainer"] {
                background-color: #f0e6ff;
                color: #1e1e1e;
            }
            [data-testid="stSidebar"] {
                background-color: #f7f2ff;
                color: #1e1e1e;
            }
            header[data-testid="stHeader"] {
                background-color: #3c1e6e;
                color: white;
                border-bottom: 4px solid #250d57;
            }
            header[data-testid="stHeader"] * {
                color: white !important;
            }
            label, .stTextInput label, .stFileUploader label {
                color: #1e1e1e !important;
                font-weight: 600;
            }
            .stTextInput input::placeholder {
                color: #444 !important;
            }
            .chat-bubble {
                padding: 10px 15px;
                border-radius: 12px;
                margin-bottom: 8px;
                max-width: 90%;
                font-weight: 500;
                display: inline-block;
            }
            .user {
                background-color: #e0ccff;
                color: #1c1c1c;
            }
            .assistant {
                background-color: #3c1e6e;
                color: #ffffff;
            }
            .big-font {
                font-size: 28px !important;
                font-weight: 700;
                color: #3c1e6e;
            }
            .stTextInput input {
                color: #1e1e1e !important;
                background-color: white !important;
            }
            .section-divider {
                border-top: 3px solid #8a6dc9;
                margin-top: 20px;
                margin-bottom: 20px;
            }
        </style>
    """, unsafe_allow_html=True)

def main():
    st.set_page_config(page_title="📘 Study Mate", page_icon="📖", layout="wide")
    apply_custom_theme()

    # Sidebar
    with st.sidebar:
        st.image("https://cdn-icons-png.flaticon.com/512/1157/1157109.png", width=100)
        st.title("📘 Study Mate")
        st.markdown("### Your AI-powered Study Buddy")
        st.markdown("Upload notes or just chat freely!")

    st.markdown("<p class='big-font'>🚀 Upload Notes or Just Chat</p>", unsafe_allow_html=True)

    left_col, right_col = st.columns([1.5, 1])
    pdf_text = ""

    # PDF Q&A
    with left_col:
        st.markdown("### 📄 Ask from PDF")
        uploaded_file = st.file_uploader("Upload PDF", type=["pdf"])
        if uploaded_file:
            with st.spinner("Extracting text..."):
                pdf_text = extract_text_from_pdf(uploaded_file)
            st.success("✅ Text extracted!")

            question = st.text_input("🔍 Ask a question from your PDF:")
            if question:
                with st.spinner("Thinking..."):
                    answer = get_answer_from_text(pdf_text, question)
                st.markdown("#### 🧠 Answer:")
                st.info(answer)

        st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

    # Chatbot Assistant
    with right_col:
        st.markdown("### 💬 Chatbot Assistant")

        if "chat_history" not in st.session_state:
            st.session_state.chat_history = []

        for msg in st.session_state.chat_history:
            css_class = "user" if msg["role"] == "user" else "assistant"
            icon = "🧑" if msg["role"] == "user" else "🤖"
            st.markdown(
                f"<div class='chat-bubble {css_class}'><b>{icon}</b> {msg['content']}</div>",
                unsafe_allow_html=True
            )

        prompt = st.text_input("🗨️ Ask anything (open-ended):")
        if prompt:
            st.session_state.chat_history.append({"role": "user", "content": prompt})

            with st.spinner("Answering..."):
                # Static instructional context
                default_context = (
                    """👋 Hey there! Ready to learn something new today?
I can help you revise, solve problems, or stay on track with your studies.
Just tell me what you need help with! 😊"""
                )
                response = get_answer_from_text(default_context, prompt)

            st.session_state.chat_history.append({"role": "assistant", "content": response})

if __name__ == "__main__":
    main()
