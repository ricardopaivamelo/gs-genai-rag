"""Assistente RAG para dados e documentos espaciais — GS 2026.1, IA Generativa.

Fluxo: upload de documentos (PDF/TXT) -> extração de texto -> chunking ->
embeddings (fastembed) -> vector store (Qdrant em memória) -> recuperação
top-k -> modelo generativo (OpenAI) responde com base nos trechos.
"""

import os
import uuid

import streamlit as st
from fastembed import TextEmbedding
from pypdf import PdfReader
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
EMBED_DIM = 384
COLLECTION = "docs_espaciais"
CHUNK_SIZE = 900
CHUNK_OVERLAP = 150
TOP_K = 4

st.set_page_config(page_title="Assistente Espacial RAG", page_icon="🛰️")
st.title("🛰️ Assistente RAG — Nova Economia Espacial")
st.caption(
    "GS 2026.1 · IA Generativa · Ricardo de Paiva Melo, Pedro Leal Murad, "
    "Jonas Alaf"
)


@st.cache_resource(show_spinner="Carregando modelo de embeddings...")
def get_embedder() -> TextEmbedding:
    return TextEmbedding(EMBED_MODEL)


def get_store() -> QdrantClient:
    if "store" not in st.session_state:
        client = QdrantClient(":memory:")
        client.create_collection(
            COLLECTION,
            vectors_config=VectorParams(size=EMBED_DIM, distance=Distance.COSINE),
        )
        st.session_state.store = client
        st.session_state.indexed_files = []
    return st.session_state.store


def extract_text(uploaded_file) -> str:
    if uploaded_file.name.lower().endswith(".pdf"):
        reader = PdfReader(uploaded_file)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    return uploaded_file.read().decode("utf-8", errors="ignore")


def chunk_text(text: str, source: str) -> list[dict]:
    chunks = []
    start = 0
    while start < len(text):
        piece = text[start : start + CHUNK_SIZE].strip()
        if len(piece) > 50:
            chunks.append({"text": piece, "source": source})
        start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks


def index_files(files) -> None:
    store = get_store()
    embedder = get_embedder()
    new_files = [f for f in files if f.name not in st.session_state.indexed_files]
    for f in new_files:
        chunks = chunk_text(extract_text(f), f.name)
        if not chunks:
            continue
        vectors = list(embedder.embed(c["text"] for c in chunks))
        store.upsert(
            COLLECTION,
            points=[
                PointStruct(id=str(uuid.uuid4()), vector=v.tolist(), payload=c)
                for v, c in zip(vectors, chunks)
            ],
        )
        st.session_state.indexed_files.append(f.name)
        st.sidebar.success(f"{f.name}: {len(chunks)} trechos indexados")


def retrieve(question: str) -> list[dict]:
    embedder = get_embedder()
    vector = list(embedder.embed([question]))[0].tolist()
    hits = get_store().query_points(COLLECTION, query=vector, limit=TOP_K).points
    return [
        {"text": h.payload["text"], "source": h.payload["source"], "score": h.score}
        for h in hits
    ]


def generate_answer(question: str, context: list[dict], api_key: str) -> str:
    from openai import OpenAI

    client = OpenAI(api_key=api_key)
    context_block = "\n\n".join(
        f"[{c['source']}]\n{c['text']}" for c in context
    )
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": (
                    "Você é um assistente técnico sobre a nova economia "
                    "espacial (clima, satélites, agricultura inteligente, "
                    "monitoramento ambiental, desastres naturais e exploração "
                    "espacial). Responda em português, usando somente as "
                    "informações dos trechos fornecidos. Se a resposta não "
                    "estiver nos trechos, diga isso claramente."
                ),
            },
            {
                "role": "user",
                "content": f"Trechos recuperados:\n{context_block}\n\n"
                f"Pergunta: {question}",
            },
        ],
        temperature=0.2,
    )
    return response.choices[0].message.content


# ---------------- Sidebar ----------------
st.sidebar.header("Configuração")
api_key = st.sidebar.text_input(
    "OpenAI API key", type="password", value=os.environ.get("OPENAI_API_KEY", "")
)
uploads = st.sidebar.file_uploader(
    "Documentos (PDF ou TXT)", type=["pdf", "txt"], accept_multiple_files=True
)
if uploads:
    index_files(uploads)
if st.session_state.get("indexed_files"):
    st.sidebar.markdown(
        "**Indexados:** " + ", ".join(st.session_state.indexed_files)
    )

# ---------------- Chat ----------------
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

question = st.chat_input("Pergunte algo sobre os documentos enviados...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        if not st.session_state.get("indexed_files"):
            answer = "Envie ao menos um documento na barra lateral para eu consultar."
        else:
            context = retrieve(question)
            if not api_key:
                trechos = "\n\n".join(
                    f"**{c['source']}** (similaridade {c['score']:.2f})\n> "
                    f"{c['text'][:300]}..."
                    for c in context
                )
                answer = (
                    "Sem chave de API configurada — exibindo apenas os "
                    f"trechos recuperados:\n\n{trechos}"
                )
            else:
                with st.spinner("Gerando resposta..."):
                    answer = generate_answer(question, context, api_key)
                with st.expander("Trechos usados como contexto"):
                    for c in context:
                        st.markdown(
                            f"**{c['source']}** (similaridade {c['score']:.2f})"
                        )
                        st.text(c["text"][:400])
        st.markdown(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer})
