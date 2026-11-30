#!/usr/bin/env python3
"""Local Streamlit chat over the thesis. History stays in the session; no cloud."""

from __future__ import annotations

import os
import sys
from pathlib import Path

_PKG = Path(__file__).resolve().parent
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
os.environ.setdefault("CHROMA_TELEMETRY_IMPLEMENTATION", "none")
os.environ.setdefault("POSTHOG_DISABLED", "1")
os.environ.pop("OPENAI_API_KEY", None)

import streamlit as st

from agent_graph import run_agent
from config import COLLECTION_NAME, EMBED_MODEL, LLM_MODEL, OLLAMA_BASE_URL
from rag import retrieve, sanitize_answer, stream_answer_with_parents


st.set_page_config(page_title="Thesis RAG (local)", page_icon="📄", layout="wide")
st.title("Thesis chatbot")
st.caption(
    f"Fully local · Ollama `{LLM_MODEL}` · embeddings `{EMBED_MODEL}` · `{OLLAMA_BASE_URL}`"
)

with st.sidebar:
    st.header("Mode")
    mode = st.radio(
        "Mode",
        ["Agent", "Thesis RAG"],
        index=0,
        help="Agent plans, calls the anomaly detector, thesis search, or risk scorer, then answers. Thesis RAG is retrieval only.",
    )
    st.header("Index")
    collection = st.text_input("Chroma collection", value=COLLECTION_NAME)
    st.markdown(
        "Agent tools: anomaly detector, hybrid thesis search (BM25 + dense + rerank), "
        "XGBoost risk level. Thesis RAG skips the planner."
    )
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

prompt = st.chat_input("Ask about the thesis (hardware, models, bridges, results)…")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        if mode == "Agent":
            try:
                result = run_agent(prompt, use_llm=True)
                trace = " → ".join(result.get("trace") or [])
                answer = result.get("answer") or "I don't know."
                if trace:
                    answer = f"{answer}\n\n`{trace}`"
            except Exception as exc:
                answer = f"Agent failed ({exc})."
            st.markdown(answer)
        else:
            try:
                parents = retrieve(prompt, collection_name=collection)
            except Exception as exc:
                st.error(
                    f"Retrieval failed ({exc}). Is Ollama running and did you ingest?"
                )
                parents = []
            placeholder = st.empty()
            chunks: list[str] = []
            try:
                for token in stream_answer_with_parents(prompt, parents):
                    chunks.append(token)
                    placeholder.markdown(sanitize_answer("".join(chunks)))
            except Exception as exc:
                chunks.append(
                    f"\n\n_Generation failed: {exc}. Check that `{LLM_MODEL}` is pulled in Ollama._"
                )
                placeholder.markdown("".join(chunks))
            answer = sanitize_answer("".join(chunks)) or "I don't know."
            st.markdown(answer)
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer,
            }
        )
