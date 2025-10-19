

import os
import json
import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

API_BASE = os.getenv("API_BASE", "http://localhost:8000")
DEFAULT_K = int(os.getenv("DEFAULT_K", "5"))

st.set_page_config(page_title="Consigli AI", page_icon="🤖", layout="wide")


# init session state

if "history" not in st.session_state:
    st.session_state.history = []
if "question" not in st.session_state:
    st.session_state.question = ""

if "_pending_clear" not in st.session_state:
    st.session_state._pending_clear = False
if "_pending_preset" not in st.session_state:
    st.session_state._pending_preset = None 


# --- APPLY FLAGS BEFORE WIDGETS

if st.session_state._pending_clear:
   
    st.session_state.history = []

    st.session_state.pop("question", None)
    
    st.session_state._pending_clear = False

if st.session_state._pending_preset is not None:
    
    st.session_state["question"] = st.session_state._pending_preset
    st.session_state._pending_preset = None

# Sidebar
with st.sidebar:
    st.title("Consigli AI")
    st.caption("Chatbot")
    api_url = "http://api:8000"
    st.divider()

    
    health = None
    models = ["gpt-4o", "gpt-4o-mini", "gpt-4.1", "gpt-4.1-mini"]  
    default_model = models[0]
    try:
        r = requests.get(f"{api_url}/health", timeout=10)
        r.raise_for_status()
        health = r.json()
        st.success("API online")

        if isinstance(health.get("models"), list) and health["models"]:
            models = health["models"]
        default_model = health.get("default_model", default_model) or default_model
    except Exception as e:
        st.error(f"API not reachable — {e}")

    # Model picker
    try:
        idx = models.index(default_model) if default_model in models else 0
    except Exception:
        idx = 0
    chosen_model = st.selectbox("Model", options=models, index=idx)
    st.caption("The selected model will be used for this request.")

    st.divider()
    k = st.slider(
        "Retriever k (chunks)", 1, 25,
        int(health.get("top_k_default", DEFAULT_K)) if health else DEFAULT_K,
        help="How many chunks to retrieve for each question"
    )


st.title("Ask your documents")


q = st.text_area(
    "Your question",
    key="question",
    placeholder="e.g., List all distinct company names across the documents.",
    height=120
)


col1, col2 = st.columns([1, 1])
with col1:
    ask_btn = st.button("Ask", type="primary", use_container_width=True)
with col2:
    clear_btn = st.button("Clear", use_container_width=True)


if clear_btn:
    st.session_state._pending_clear = True
    st.rerun()

def call_ask(question: str, k_val: int, model_name: str):
    payload = {"question": question, "k": k_val, "model": model_name}
    r = requests.post(f"{api_url}/ask", json=payload, timeout=120)
    r.raise_for_status()
    return r.json()


if ask_btn and st.session_state.get("question", "").strip():
    if not health:
        st.error("API not reachable. Check the sidebar health and URL.")
    else:
        with st.spinner("Thinking..."):
            try:
                resp = call_ask(st.session_state.question.strip(), k, chosen_model)
                st.session_state.history.insert(0, {  
                    "question": st.session_state.question.strip(),
                    "answer": resp.get("answer", ""),
                    "sources": resp.get("sources", []),
                    "model": resp.get("model", chosen_model),
                })
                st.rerun()


                st.rerun()
            except requests.HTTPError as e:
                st.error(f"Server error: {e.response.text}")
            except Exception as e:
                st.error(f"Request failed: {e}")

# Render history 
for i, turn in enumerate(st.session_state.history, start=1):
    st.markdown(f"**You:** {turn['question']}")
    st.markdown(f"**Answer** _(model: {turn.get('model','?')})_:\n\n{turn['answer']}")
    if turn.get("sources"):
        with st.expander("Sources"):
            srcs = sorted(set(turn["sources"]))
            st.code("\n".join(srcs), language="text")
    st.divider()


if st.session_state.history:
    last = st.session_state.history[0]  
    fname = "answer.txt"
    content = (
        f"Q: {last['question']}\n\nModel: {last.get('model','?')}\n\nA:\n{last['answer']}\n\nSources:\n"
        + "\n".join(sorted(set(last.get("sources", []))))
    )
    st.download_button("Download last answer", content, file_name=fname, mime="text/plain")

