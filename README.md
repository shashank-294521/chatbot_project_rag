# RAG-Based AI Chatbot

## Overview

This project is a **Retrieval-Augmented Generation (RAG) Based AI Chatbot** that allows users to interact with their own data sources such as PDF files and website links. The chatbot retrieves relevant information from uploaded content and generates accurate responses using Large Language Models (LLMs).

The project is built using:

* Python
* Streamlit
* LangChain
* FAISS Vector Database
* Hugging Face Embeddings
* Groq LLM API
* PyPDF
* Recursive Text Splitter

---

# Features

* Upload PDF documents
* Add website links for context
* Chat with uploaded documents and URLs
* Context-aware AI responses
* Fast semantic search using FAISS
* Clean and interactive Streamlit UI
* Conversational memory support
* Retrieval-based accurate answers
* Easy integration with different LLMs

---

# Tech Stack

| Technology                     | Purpose         |
| ------------------------------ | --------------- |
| Python                         | Backend Logic   |
| Streamlit                      | User Interface  |
| LangChain                      | RAG Pipeline    |
| FAISS                          | Vector Database |
| HuggingFace Embeddings         | Text Embeddings |
| Groq API                       | LLM Inference   |
| PyPDF                          | PDF Processing  |
| RecursiveCharacterTextSplitter | Chunking Text   |

---

# Project Architecture

```text
User Input
   ↓
PDF / URL Upload
   ↓
Text Extraction
   ↓
Text Chunking
   ↓
Embedding Generation
   ↓
FAISS Vector Store
   ↓
Retriever
   ↓
LLM (Groq)
   ↓
AI Generated Response
```

---



# Installation

## 1. Clone Repository

```bash
git clone https://github.com/your-username/rag-chatbot.git
cd rag-chatbot
```

---



# Required Libraries

```txt
streamlit
langchain
langchain-community
langchain-groq
langchain-huggingface
faiss-cpu
sentence-transformers
pypdf
langchain-text-splitters
beautifulsoup4
requests
```

---

# Environment Variables

Create a `.env` file in the root directory.

```env
GROQ_API_KEY=your_api_key
```

---

# Run the Project

```bash
streamlit run app.py
```

---

# How It Works

## Step 1: Upload PDF or Add Website URL

The user uploads a PDF file or enters a website link.

## Step 2: Text Extraction

The system extracts text from PDFs or web pages.

## Step 3: Text Chunking

Large text is split into smaller chunks using Recursive Character Text Splitter.

## Step 4: Generate Embeddings

Embeddings are created using Hugging Face embedding models.

## Step 5: Store in Vector Database

Embeddings are stored inside FAISS for semantic retrieval.

## Step 6: User Query

User asks questions related to uploaded content.

## Step 7: Retrieval + Generation

Relevant chunks are retrieved and passed to the LLM to generate accurate responses.

---

# Example Use Cases

* AI PDF Assistant
* Research Paper Chatbot
* Website Knowledge Assistant
* Resume Analyzer
* Company Document Chatbot
* Educational AI Assistant
* Customer Support Knowledge Base

---

# Future Improvements

* Multi-file upload support
* Chat history persistence
* Voice assistant integration
* Authentication system
* Hybrid search
* OCR support for scanned PDFs
* Docker deployment
* Cloud deployment
* Multi-modal RAG support

---

# Challenges Faced

* Handling invalid URLs
* Extracting clean website content
* Improving retrieval accuracy
* Maintaining conversational context
* Chunk optimization for better retrieval

---

# Learning Outcomes

Through this project, I learned:

* RAG pipeline implementation
* Vector databases and embeddings
* Prompt engineering
* LLM integration
* Semantic search
* LangChain workflow
* Streamlit deployment
* Document processing techniques

---

# Screenshots

Add project screenshots here.

```text
assets/screenshots/
```

---

# Contributing

Contributions are welcome.

1. Fork the repository
2. Create a new branch
3. Commit changes
4. Push to branch
5. Create Pull Request

---

# License

This project is licensed under the MIT License.

---

# Author

**Shashank**

Software Engineer | AI & ML Enthusiast

---

# Tags

`RAG` `AI` `LLM` `LangChain` `FAISS` `Chatbot` `Python` `MachineLearning` `GenerativeAI` `VectorDatabase` `HuggingFace` `Groq` `Streamlit`
