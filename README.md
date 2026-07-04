# RAG Chat

A retrieval-augmented question-answering assistant that answers **strictly from a document you provide**, built on **AWS Bedrock**. Ask a question and it finds the most relevant passage in your knowledge base and generates a grounded answer — or tells you it doesn't know when the answer isn't there.

Runs as a **Streamlit web app** or a **command-line tool**.

---

## How it works

1. **Ingest** — your source document (`knowledge.txt`) is split into paragraph-sized chunks.
2. **Embed** — each chunk becomes a 1024-dimension vector via Amazon Titan Text Embeddings V2, stored once in `knowledge_base.json`.
3. **Retrieve** — your question is embedded the same way and compared against every chunk by cosine similarity to find the best match.
4. **Ground** — if the match is strong enough, the passage goes to Amazon Nova Lite with a strict instruction to answer *only* from that passage. If nothing is relevant enough, it replies: *"I don't know based on the provided information."*
5. **Remember** — each question-and-answer pair is saved to a local SQLite database, so conversations survive a restart.

---

## Tech stack

| Layer | Choice |
|-------|--------|
| AI / Cloud | AWS Bedrock — Titan Text Embeddings V2 (retrieval) + Nova Lite (generation), via the Converse API |
| Backend | Python, NumPy for vector math |
| Storage | JSON vector store + SQLite for chat history |
| UI | Streamlit |
| Config | python-dotenv |

---

## Setup

**Prerequisites:** Python 3.10+, and an AWS account with Bedrock model access enabled for *Titan Text Embeddings V2* and *Nova Lite*.

**1. Clone and install**
```bash
git clone <your-repo-url>
cd <repo>
pip install streamlit numpy boto3 python-dotenv
```

**2. Add your AWS credentials** — create a `.env` file (already gitignored):
```
AWS_ACCESS_KEY_ID=your_key
AWS_SECRET_ACCESS_KEY=your_secret
AWS_DEFAULT_REGION=us-east-1
```

**3. Add your knowledge** — put whatever text you want to query in `knowledge.txt`, one topic per paragraph (blank line between paragraphs).

**4. Build the vector store** — run the CLI once to embed `knowledge.txt` into `knowledge_base.json`:
```bash
python rag.py
```

---

## Run

**Web app:**
```bash
streamlit run app.py
```

**Command line:**
```bash
python rag.py
```
Type your questions, or `quit` to exit.

---

## Try it

With the included knowledge base, ask:
- *"What is RAG and why use it instead of fine-tuning?"*
- *"Which models does this system use?"*
- *"How does it avoid hallucinating?"*
- *"What are the known limitations?"*

Then ask something off-topic (*"What's the weather?"*) to watch it correctly refuse.

---

## Design notes

- Retrieved context rides along for a single generation and is **never written to history**, keeping the saved transcript clean.
- All database writes use **parameterized queries**, so user input can't be interpreted as SQL.
- Generation runs at **temperature 0** for deterministic, grounded answers.

---

## Limitations & future work

A deliberately compact implementation. Known limitations and next steps:

- **Retrieval is a linear scan** over all vectors — fine for a small corpus, but a production version would use a vector database with approximate-nearest-neighbor indexing.
- **Only the single best chunk is retrieved.** Questions whose answers span multiple passages would benefit from retrieving several chunks and reranking.
- **One fixed session, no retry logic** around Bedrock calls — multi-session support and resilient error handling are the natural next steps.
