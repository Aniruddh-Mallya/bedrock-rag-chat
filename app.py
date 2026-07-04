import streamlit as st
import json

# Reuse the engine unchanged — import the pieces we need.
from rag import (
    search, augment, generate, remember,
    init_db, load_history, save_turn,
)

SESSION_ID = "default"
SCORE_THRESHOLD = 0.15


# ---------- one-time setup (guarded: runs once, survives reruns) ----------

# Knowledge base: load the frozen vectors once into session_state.
if "knowledge_base" not in st.session_state:
    with open("knowledge_base.json", encoding="utf-8") as f:
        st.session_state.knowledge_base = json.load(f)

# DB connection: open the file ONCE, reuse the live connection every rerun.
if "conn" not in st.session_state:
    st.session_state.conn = init_db()

# Notepad: on first load, rebuild it from SQLite. On later reruns, the key
# already exists, so this is skipped and accumulated history is preserved.
if "messages" not in st.session_state:
    st.session_state.messages = load_history(st.session_state.conn, SESSION_ID)

# Short handles (these ARE re-bound every rerun — but they point at the
# session_state objects that survive, so nothing is lost).
conn = st.session_state.conn
knowledge_base = st.session_state.knowledge_base


# ---------- render existing history every rerun ----------

st.title("RAG Chat")

# Full repaint: because the script reruns top-to-bottom, we redraw the WHOLE
# conversation from the notepad each pass, not just the newest bubble.
# messages holds Bedrock shape: {"role", "content": [{"text": ...}]}.
for msg in st.session_state.messages:
    role = msg["role"]
    text = msg["content"][0]["text"]
    with st.chat_message(role):
        st.markdown(text)


# ---------- handle a new user message ----------

# st.chat_input returns the typed string on the rerun it's submitted, else None.
if query := st.chat_input("Ask something..."):

    # Draw the user's bubble immediately this rerun.
    with st.chat_message("user"):
        st.markdown(query)

    # --- retrieval: identical logic to the while-loop, untouched ---
    results = search(query, knowledge_base, top_k=1)
    score, text = results[0]

    if score < SCORE_THRESHOLD:
        reply = "I don't know based on the provided information."
    else:
        # Augmented turn rides along for ONE generation, then is discarded —
        # it never enters the notepad. messages + [augmented_turn], exactly
        # as before. The chunk stays ephemeral.
        augmented_turn = augment(text, query)
        messages_to_send = st.session_state.messages + [augmented_turn]
        assistant_message = generate(messages_to_send)
        reply = assistant_message["content"][0]["text"]

    # Draw the assistant bubble.
    with st.chat_message("assistant"):
        st.markdown(reply)

    # --- dual write: notepad AND disk, both get the CLEAN pair ---
    # remember() appends the clean user+assistant pair to the in-memory notepad.
    remember(st.session_state.messages, query, reply)
    # save_turn() writes the same clean strings to SQLite (weak turns too).
    save_turn(conn, SESSION_ID, query, reply)