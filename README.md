# Smart Building IEQ & HVAC Retrieval-Augmented Generation (RAG) Engine

A lightweight, local Retrieval-Augmented Generation (RAG) pipeline built with **LangChain**, **FAISS**, and **Scikit-Learn**. This engine ingests technical research on deep learning for Indoor Environmental Quality (IEQ) and HVAC optimization, filters out bibliography noise, indexes document chunks into a vector store, and provides an interactive CLI for querying technical specifications.

# Key Features
- **Automated Ingestion & Chunking:** Downloads and parses technical PDF literature using `PyPDFLoader` and `RecursiveCharacterTextSplitter`.
- **Bibliography & Noise Filtering:** Automatically strips reference sections to prevent keyword-dense citations from polluting vector search results.
- **Zero-API-Cost Local Vector Search:** Combines custom `TfidfVectorizer` embeddings with Facebook AI Similarity Search (`FAISS`) for sub-second local retrieval without external API keys.
- **Interactive Q&A CLI:** Supports live terminal querying with source-page attribution and extractive answer synthesis.

# Project Structure
- `rag_pipeline.py` — Main ingestion, FAISS vector indexing, and interactive RAG chain script.
- `requirements.txt` — Python package dependencies pinned for Windows/Linux compatibility.

# Quickstart

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
