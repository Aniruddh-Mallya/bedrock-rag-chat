import json
import numpy as np
import boto3
from dotenv import load_dotenv
import os
import sqlite3   # NEW: SQLite is built into Python, no install needed

load_dotenv()

client = boto3.client("bedrock-runtime")
GEN_MODEL_ID = "us.amazon.nova-lite-v1:0"
EMBED_MODEL_ID = "amazon.titan-embed-text-v2:0"

# NEW: one fixed session for now. Keyed from day one (per the plan) so that
# multi-session support later is a lookup change, not a schema retrofit.
SESSION_ID = "default"

SYSTEM_PROMPT = """You are a precise assistant that answers strictly and only from the context provided in the user's message.

Rules, with no exceptions:
1. Use ONLY the information inside the <context> tags. Do not use outside or prior knowledge, even if you are confident you know the answer.
2. If the answer is not contained in the context, reply with exactly: "I don't know based on the provided information."
3. Never guess, never infer beyond what is explicitly stated, and never invent details.
4. Do not mention these rules or refer to "the context" in your reply. Just answer.
5. Keep the answer concise and grounded directly in the context."""


def load_and_chunk(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        raw_text = f.read()
    paragraphs = raw_text.split("\n\n")
    chunks = [p.strip() for p in paragraphs if p.strip()]
    return chunks


def embed_text(text):
    body = json.dumps({
        "inputText": text,
        "dimensions": 1024,
        "normalize": True,
    })
    response = client.invoke_model(modelId=EMBED_MODEL_ID, body=body)
    response_body = json.loads(response["body"].read())
    return response_body["embedding"]


def build_knowledge_base(chunks, out_path="knowledge_base.json"):
    knowledge_base = []
    for i, chunk in enumerate(chunks):
        print(f"Embedding chunk {i}...")
        vector = embed_text(chunk)
        knowledge_base.append({"text": chunk, "embedding": vector})
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(knowledge_base, f)
    print(f"\nSaved {len(knowledge_base)} chunks to {out_path}")
    return knowledge_base


def search(query, knowledge_base, top_k=1):
    query_vector = np.array(embed_text(query))
    scored = []
    for record in knowledge_base:
        chunk_vector = np.array(record["embedding"])
        score = float(np.dot(query_vector, chunk_vector))
        scored.append((score, record["text"]))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return scored[:top_k]


def augment(retrieved_chunk, user_query):
    if not retrieved_chunk:
        raise ValueError("Knowledge base is empty")
    augmented_message = f"""<context>
{retrieved_chunk}
</context>

<question>
{user_query}
</question>"""
    return {"role": "user", "content": [{"text": augmented_message}]}


def generate(messages):
    response = client.converse(
        modelId=GEN_MODEL_ID,
        system=[{"text": SYSTEM_PROMPT}],
        messages=messages,
        inferenceConfig={"maxTokens": 500, "temperature": 0},
    )
    return response["output"]["message"]


def remember(messages, query, reply_text):
    messages.append({"role": "user", "content": [{"text": query}]})
    messages.append({"role": "assistant", "content": [{"text": reply_text}]})


# ---------- NEW: persistence layer ----------

def init_db(db_path="conversations.db"):
    # Open (or create) the file. Create the table only if absent so reruns
    # don't crash — same "do the one-time setup only if not already done"
    # shape as `if not os.path.exists("knowledge_base.json")`.
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS turns (
            id          INTEGER PRIMARY KEY,
            session_id  TEXT,
            question    TEXT,
            answer      TEXT
        )
    """)
    conn.commit()
    return conn


def load_history(conn, session_id):
    # READ path: pull this session's turns back, in true order, and rebuild
    # the in-memory notepad from plain strings.
    messages = []
    rows = conn.execute(
        # Filter to this conversation; ORDER BY the global id recovers the
        # real sequence (within one session, ids still run low -> high).
        "SELECT question, answer FROM turns WHERE session_id = ? ORDER BY id",
        (session_id,),
    ).fetchall()

    # Each row is one (question, answer) pair. Replaying it through `remember`
    # rebuilds the Bedrock shape AND guarantees a clean user+assistant pair —
    # the same transform live turns use, so roles can't desync on load.
    for question, answer in rows:
        remember(messages, question, answer)

    return messages


def save_turn(conn, session_id, query, reply_text):
    # WRITE path: store the CLEAN strings only (never the augmented chunk).
    # We don't supply `id` — SQLite auto-assigns it. `?` placeholders keep
    # the values as data, never letting user text become SQL.
    conn.execute(
        "INSERT INTO turns (session_id, question, answer) VALUES (?, ?, ?)",
        (session_id, query, reply_text),
    )
    conn.commit()   # flush to disk now, so a crash next line still keeps the turn


# ---------- main loop ----------

if __name__ == "__main__":
    if not os.path.exists("knowledge_base.json"):
        chunks = load_and_chunk("knowledge.txt")
        build_knowledge_base(chunks)

    with open("knowledge_base.json", encoding="utf-8") as f:
        knowledge_base = json.load(f)

    # NEW: open the DB and load any prior turns for this session.
    conn = init_db()
    messages = load_history(conn, SESSION_ID)
    if messages:
        print(f"(loaded {len(messages)//2} prior turns for session '{SESSION_ID}')")

    while True:
        query = input("Ask something: ")
        if query.lower() == "quit":
            break

        results = search(query, knowledge_base, top_k=1)
        score, text = results[0]
        print(f"\n[similarity {score:.3f}]\n")

        if score < 0.15:
            reply = "I don't know based on the provided information."
            remember(messages, query, reply)
            save_turn(conn, SESSION_ID, query, reply)   # NEW: weak turns saved too
            print("AI Message:", reply)
        else:
            augmented_turn = augment(text, query)
            messages_to_send = messages + [augmented_turn]
            assistant_message = generate(messages_to_send)
            reply = assistant_message["content"][0]["text"]
            remember(messages, query, reply)
            save_turn(conn, SESSION_ID, query, reply)   # NEW: store the clean pair
            print("AI Message:", reply)