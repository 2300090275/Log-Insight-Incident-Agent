import streamlit as st
import pandas as pd
from backend import (
    parse_logs,
    detect_anomalies,
    build_vector_db,
    generate_ai_summary,
    answer_query
)

st.set_page_config(page_title="Log Insight Agent", page_icon="", layout="wide")

# --- UI ---
st.markdown("<h2 style='text-align:center;'> Log Insight Incident Agent — Interactive</h2>", unsafe_allow_html=True)
st.sidebar.header("⚙️ Settings")

backend = st.sidebar.selectbox("LLM Backend", ["Gemini API", "Local Transformers", "Fallback heuristic"])
gemini_api_key = None
if backend == "Gemini API":
    gemini_api_key = st.sidebar.text_input("Gemini API Key", type="password")

chunk_words = st.sidebar.slider("Chunk size (words)", 300, 3000, 1000, step=100)
contamination = st.sidebar.slider("Anomaly contamination", 0.01, 0.2, 0.05, step=0.01)
max_tokens = st.sidebar.slider("Max tokens for LLM output", 200, 1000, 400)

if "logs_df" not in st.session_state:
    st.session_state["logs_df"] = pd.DataFrame()
if "summary" not in st.session_state:
    st.session_state["summary"] = ""
if "query_result" not in st.session_state:
    st.session_state["query_result"] = ""

# --- Upload Logs ---
uploaded = st.file_uploader("Upload your log files", accept_multiple_files=True, type=["txt", "log"])
if uploaded:
    df = pd.DataFrame()
    for f in uploaded:
        content = f.read().decode("utf-8", errors="ignore")
        parsed = parse_logs(content)
        parsed["source"] = f.name
        df = pd.concat([df, parsed], ignore_index=True)
    st.session_state["logs_df"] = df
    st.success(f"Loaded {len(df)} log lines ")

df = st.session_state["logs_df"]

# --- View Logs ---
if not df.empty:
    st.dataframe(df.head(200))

# --- Detect Anomalies ---
if st.button("Run Anomaly Detection"):
    if df.empty:
        st.warning("No logs to analyze.")
    else:
        with st.spinner("Detecting anomalies..."):
            st.session_state["logs_df"] = detect_anomalies(df, contamination)
            build_vector_db(df["message"].tolist())
            st.success("Anomaly detection complete!")

# --- Generate Summary ---
if st.button("Generate Summary"):
    if df.empty:
        st.warning("Upload logs first.")
    else:
        with st.spinner("Generating summary..."):
            messages = df["message"].tolist()
            summary = generate_ai_summary(messages, backend, gemini_api_key,
                                          chunk_size_words=chunk_words, max_tokens_each=max_tokens)
            st.session_state["summary"] = summary
            st.success("Summary generated!")

if st.session_state["summary"]:
    st.markdown("### AI Summary")
    st.info(st.session_state["summary"])

# --- NEW SECTION: Ask the Agent ---
st.markdown("---")
st.markdown("### Ask the Agent")
user_prompt = st.text_input("Ask any question about your logs (e.g., 'What are the main errors?', 'Which service failed?')")

if st.button("Ask Now"):
    if df.empty:
        st.warning("No logs uploaded yet.")
    elif not user_prompt.strip():
        st.warning("Please enter a question.")
    else:
        with st.spinner("Thinking..."):
            messages = df["message"].tolist()
            answer = answer_query(user_prompt, messages, backend, gemini_api_key,
                                  chunk_size_words=chunk_words, max_tokens_each=max_tokens)
            st.session_state["query_result"] = answer
            st.success(" Query answered!")

if st.session_state["query_result"]:
    st.markdown("### Agent’s Response")
    st.write(st.session_state["query_result"])
