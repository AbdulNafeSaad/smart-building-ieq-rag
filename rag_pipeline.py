import os
import re
import urllib.request
import warnings

warnings.filterwarnings("ignore")

from sklearn.feature_extraction.text import TfidfVectorizer
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.embeddings import Embeddings
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda


class LocalSklearnEmbeddings(Embeddings):
    """Lightweight TF-IDF embeddings for fast local FAISS indexing."""

    def __init__(self):
        self.vectorizer = TfidfVectorizer(stop_words="english", max_features=768)
        self.fitted = False

    def embed_documents(self, texts):
        matrix = self.vectorizer.fit_transform(texts).toarray()
        self.fitted = True
        return matrix.astype("float32").tolist()

    def embed_query(self, text):
        if not self.fitted:
            self.vectorizer.fit([text])
            self.fitted = True
        vec = self.vectorizer.transform([text]).toarray()[0]
        return vec.astype("float32").tolist()


def is_clean_chunk(text):
    """Filter out bibliography and reference list chunks."""
    lower = text.lower()
    if "references\n" in lower or "accessed:" in lower:
        return False
    # Skip chunks with heavy citation numbering like "1. ... 2. ... 3. ..."
    citation_matches = re.findall(r"\b\d+\.\s+[A-Z][a-z]+,", text)
    return len(citation_matches) < 2


def local_rag_synthesizer(prompt_val):
    """Extractive synthesizer ranking context sentences against the query."""
    full_text = prompt_val.to_string()
    parts = full_text.split("Question:")
    context_part = (
        parts[0]
        .replace("Human:", "")
        .replace("Context:", "")
        .strip()
    )
    question_part = parts[-1].strip() if len(parts) > 1 else ""

    sentences = [
        re.sub(r"\s+", " ", s.strip())
        for s in re.split(r"(?<=[.!?])\s+", context_part)
        if len(s.strip()) > 45
    ]

    stop = {"what", "are", "the", "and", "for", "with", "how", "does", "from", "that"}
    q_words = {
        w for w in re.findall(r"\w+", question_part.lower())
        if w not in stop and len(w) > 2
    }

    scored = []
    for idx, s in enumerate(sentences):
        s_words = set(re.findall(r"\w+", s.lower()))
        overlap = len(q_words.intersection(s_words))
        scored.append((overlap, -idx, s))

    scored.sort(reverse=True)
    top_points = []
    for _, _, s in scored:
        if s not in top_points:
            top_points.append(s)
        if len(top_points) == 4:
            break

    if not top_points:
        return context_part[:400]
    return "- " + "\n- ".join(top_points)


def build_rag_pipeline():
    pdf_file = "enterprise_document.pdf"
    pdf_url = "https://arxiv.org/pdf/2509.26187.pdf"

    if not os.path.exists(pdf_file):
        print(f"Downloading {pdf_file}...")
        req = urllib.request.Request(pdf_url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req) as resp, open(pdf_file, "wb") as out:
            out.write(resp.read())

    print("Loading and chunking technical PDF...")
    loader = PyPDFLoader(pdf_file)
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=120)
    raw_splits = splitter.split_documents(docs)

    splits = [s for s in raw_splits if is_clean_chunk(s.page_content)]
    print(f"Indexed {len(splits)} clean chunks (filtered {len(raw_splits) - len(splits)} reference chunks).")

    embeddings = LocalSklearnEmbeddings()
    vectorstore = FAISS.from_documents(documents=splits, embedding=embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    llm = RunnableLambda(local_rag_synthesizer)
    template = "Context:\n{context}\n\nQuestion:\n{input}"
    prompt = ChatPromptTemplate.from_template(template)
    doc_chain = create_stuff_documents_chain(llm, prompt)
    return create_retrieval_chain(retriever, doc_chain)


if __name__ == "__main__":
    rag_chain = build_rag_pipeline()

    default_query = (
        "What deep learning models, datasets, and environmental parameters "
        "are used to forecast indoor air quality and optimize HVAC?"
    )
    print(f"\n[Sample Query]: {default_query}")
    res = rag_chain.invoke({"input": default_query})
    print("\n--- Extracted RAG Answer ---")
    print(res["answer"])

    #print("\n" + "=" * 60)
    print("Interactive RAG Terminal Ready! Type 'exit' to quit.")
   # print("=" * 60)

    while True:
        user_q = input("\nAsk a question about the paper: ").strip()
        if user_q.lower() in {"exit", "quit", "q"}:
            print("Exiting RAG pipeline.")
            break
        if not user_q:
            continue

        result = rag_chain.invoke({"input": user_q})
        print("\n--- Top Retrieved Sources ---")
        for i, doc in enumerate(result["context"], 1):
            page = doc.metadata.get("page", "N/A")
            snippet = re.sub(r"\s+", " ", doc.page_content)[:140]
            print(f"[{i}] Page {page}: {snippet}...")

        print("\n--- Extracted Answer ---")
        print(result["answer"])