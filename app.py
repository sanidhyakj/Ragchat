import streamlit as st
import uuid
from fetch import answer_query  # Must return (answer: str, sources: List[str])

# === PAGE CONFIG ===
st.set_page_config(page_title="Smart PDF Assistant", page_icon="📘", layout="wide")

# === SESSION INIT ===
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if "messages" not in st.session_state:
    st.session_state.messages = [{
        "role": "assistant",
        "content": "👋 Welcome! I’m your smart PDF assistant. Ask me anything from the documents."
    }]

# === CSS ===
st.markdown("""
<style>
.main-header {
    text-align: center;
    padding: 1rem;
    background: linear-gradient(90deg, #005bea 0%, #00c6fb 100%);
    color: white;
    border-radius: 12px;
    margin-bottom: 2rem;
}
.source-item {
    background-color: #000000;
    padding: 0.6rem;
    margin: 0.3rem 0;
    border-left: 4px solid #2196f3;
    border-radius: 6px;
    font-size: 0.9rem;
}
</style>
""", unsafe_allow_html=True)

# === SIDEBAR ===
with st.sidebar:
    st.markdown("### 📄 PDF Chat Settings")
    show_sources = st.checkbox("Show Sources", value=True)

    if "messages" in st.session_state:
        total_msgs = len(st.session_state.messages)
        user_qs = sum(1 for m in st.session_state.messages if m["role"] == "user")
        st.markdown("### 📊 Stats")
        st.metric("Messages", total_msgs)
        st.metric("User Questions", user_qs)

    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = [{
            "role": "assistant",
            "content": "👋 Welcome! I’m your smart PDF assistant. Ask me anything from the documents."
        }]
        st.rerun()

# === HEADER ===
st.markdown("""
<div class="main-header">
    <h1>📘 Smart PDF Assistant</h1>
    <p>Ask your questions about the indexed content or documents stored in your system</p>
</div>
""", unsafe_allow_html=True)

# === DISPLAY CHAT ===
st.markdown("### 💬 Chat")
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"], unsafe_allow_html=True)
        if msg["role"] == "assistant" and show_sources and msg.get("sources"):
            with st.expander("📄 Sources", expanded=False):
                for s in msg["sources"]:
                    st.markdown(f'<div class="source-item">📎 {s}</div>', unsafe_allow_html=True)

# === CHAT INPUT ===
query = st.chat_input("💭 Ask a question...")

if query:
    # Add user message
    st.session_state.messages.append({
        "role": "user",
        "content": query
    })

    # Display user message
    with st.chat_message("user"):
        st.markdown(query)

    # Generate assistant response
    with st.chat_message("assistant"):
        with st.spinner("🤖 Thinking..."):
            try:
                answer, sources = answer_query(query)

                st.markdown(answer)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources or []
                })

            except Exception as e:
                error_msg = f"❌ Error: {str(e)}"
                st.error(error_msg)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_msg
                })

    st.rerun()

# === AUTO SCROLL TO BOTTOM ===
st.markdown("""
<script>
setTimeout(() => {
    window.scrollTo(0, document.body.scrollHeight);
}, 100);
</script>
""", unsafe_allow_html=True)
