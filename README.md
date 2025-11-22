# Multi-Modal RAG-Based Chatbot 

## Overview
This project implements a multimodal RAG system capable of ingesting complex financial PDFs containing **Text**, **Tables**, as well as **Charts**. It utilizes a **Decoupled Indexing** strategy to ensure high-precision retrieval.

## Architecture

* **Ingestion:** * Text: Semantic Chunking (RecursiveCharacterTextSplitter)
    * Tables: Extracted as JSON structures for precise LLM analysis.
    * Charts: Processed via **Gemini-2.5-flash (VLM)** to generate semantic visual descriptions.
* **Retrieval:** ChromaDB (Vector Store) + `all-MiniLM-L6-v2` embeddings.
* **Generation:** Gemini-2.5-flash with a context-aware "Analyst" persona.
* **UI:** Streamlit with interactive Source Cards (Text, Image, Tables).

## Features
*  **Multi-Modal:** Understands Charts & Tables, not just text.
*  **Citation-Backed:** Every answer links to specific page-level sources.
*  **Interactive UI:** View the actual chart/table snapshot used for the answer.
*  **Context Router:** Rewrites follow-up questions based on chat history.

## Setup
1. Clone the repository.
2. Install dependencies: `pip install -r requirements.txt`
3. Install Tesseract OCR. (Optional)
4. Add your Google API Key in `config.py`.
5. Run the app: `streamlit run app.py`