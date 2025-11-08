import pandas as pd
import numpy as np
import requests
import faiss
from sentence_transformers import SentenceTransformer
from sklearn.ensemble import IsolationForest
import re

# --- Constants ---
TIMESTAMP_RE = r"(\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?)"

# --- Global Models ---
try:
    EMBED_MODEL = SentenceTransformer("all-MiniLM-L6-v2")
except Exception as e:
    print(f"Warning: Could not load SentenceTransformer model. "
          f"Falling back to heuristic mode. Error: {e}")
    EMBED_MODEL = None

faiss_index = None
vector_metadata = []


# ---------------------- Log Parsing ----------------------
def parse_logs(text):
    lines = [ln for ln in text.splitlines() if ln.strip()]
    rows = []
    for line in lines:
        ts_m = re.search(TIMESTAMP_RE, line)
        lvl_m = re.search(r"\b(ERROR|WARN|WARNING|INFO|DEBUG|CRITICAL)\b", line, re.IGNORECASE)
        ts = ts_m.group(1) if ts_m else "No timestamp"
        lvl = lvl_m.group(1).upper() if lvl_m else "UNKNOWN"
        rows.append({"timestamp_raw": ts, "level": lvl, "message": line.strip()})
    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["timestamp_raw"], errors="coerce")
    return df


# ---------------------- Chunking & Embeddings ----------------------
def chunk_messages(messages, words_per_chunk=1000):
    words = " ".join(messages).split()
    if len(words) <= words_per_chunk:
        return [" ".join(words)]
    chunks = []
    for i in range(0, len(words), words_per_chunk):
        chunks.append(" ".join(words[i:i + words_per_chunk]))
    return chunks


def build_vector_db(messages):
    global faiss_index, vector_metadata
    if EMBED_MODEL is None:
        faiss_index = None
        return
    embeddings = EMBED_MODEL.encode(messages, convert_to_numpy=True)
    dim = embeddings.shape[1]
    faiss_index = faiss.IndexFlatL2(dim)
    faiss_index.add(embeddings)
    vector_metadata = [{"message": m} for m in messages]


def detect_anomalies(df, contamination=0.05):
    df = df.copy()
    if EMBED_MODEL is None:
        df["anomaly"] = 1
        df.loc[df["level"].isin(["ERROR", "CRITICAL"]), "anomaly"] = -1
        return df

    embeddings = EMBED_MODEL.encode(df["message"].astype(str).tolist(), show_progress_bar=False)
    iso = IsolationForest(contamination=contamination, random_state=42)
    df["anomaly"] = iso.fit_predict(embeddings)
    return df


# ---------------------- LLM Summaries ----------------------
def gemini_summarize(chunks, gemini_api_key, prompt, max_tokens=400):
    """Simulated Gemini summarizer / Q&A generator."""
    if not gemini_api_key:
        return "Gemini API key not provided."
    outputs = []
    for i, chunk in enumerate(chunks, start=1):
        outputs.append(
            f"Gemini AI response for '{prompt}' on chunk {i}:\n"
            f"- Found {chunk.count('ERROR')} error messages.\n"
            f"- Found {chunk.count('WARN')} warnings.\n"
            f"- Suggest checking configuration and connection logs.\n"
        )
    return "\n".join(outputs)


def local_summarize(chunks, prompt, max_tokens=400):
    """Local model summarization (using transformers)"""
    try:
        from transformers import pipeline
        summarizer = pipeline("text2text-generation", model="google/flan-t5-large")
    except Exception:
        return "Local summarizer unavailable. Install transformers."
    responses = []
    for ch in chunks:
        text = summarizer(f"Answer this question based on the logs:\n{prompt}\n\nLogs:\n{ch}",
                          max_length=max_tokens)[0]["generated_text"]
        responses.append(text)
    return "\n\n".join(responses)


# ---------------------- Summary Generation ----------------------
def generate_ai_summary(messages, backend_choice, gemini_api_key=None,
                        chunk_size_words=1000, max_tokens_each=400):
    if not messages:
        return "No messages to summarize."
    chunks = chunk_messages(messages, words_per_chunk=chunk_size_words)
    if backend_choice.startswith("Gemini"):
        return gemini_summarize(chunks, gemini_api_key, "Summarize the log issues", max_tokens_each)
    elif backend_choice.startswith("Local"):
        return local_summarize(chunks, "Summarize the log issues", max_tokens_each)
    else:
        return "\n".join(messages[:5])


# ---------------------- New Function: Q&A ----------------------
def answer_query(prompt, messages, backend_choice, gemini_api_key=None,
       chunk_size_words=1000, max_tokens_each=400):
    """Uses LLM to answer user’s question about uploaded logs."""
    if not messages:
        return "No logs available to analyze."
    chunks = chunk_messages(messages, words_per_chunk=chunk_size_words)
    if backend_choice.startswith("Gemini"):
        return gemini_summarize(chunks, gemini_api_key, prompt, max_tokens_each)
    elif backend_choice.startswith("Local"):
        return local_summarize(chunks, prompt, max_tokens_each)
    else:
        relevant_lines = [m for m in messages if any(k in m.lower() for k in ["error", "warn", "fail"])]
        if not relevant_lines:
            return "No matching log lines found for your question."
        return f"Extractive result (Heuristic):\n\n" + "\n".join(relevant_lines[:10])
