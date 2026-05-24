import csv
import os
import tempfile
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from dotenv import load_dotenv
from langchain.schema import Document
from langchain_groq import ChatGroq

load_dotenv()

API_KEY = os.getenv("GROQ_API_KEY")

if not API_KEY:
    raise ValueError("GROQ_API_KEY not found in .env file")


VIDEO_EXTENSIONS = {
    ".mp4",
    ".mov",
    ".mkv",
    ".webm",
    ".avi",
    ".mpeg",
    ".mpg",
    ".mp3",
    ".wav",
    ".m4a",
}

SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".txt",
    ".md",
    ".csv",
    ".json",
    ".html",
    ".htm",
    ".docx",
    ".xlsx",
    ".xls",
    ".pptx",
    *VIDEO_EXTENSIONS,
}

RELEVANCE_DISTANCE_THRESHOLD = 1.15


def get_embeddings():
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


def get_llm(temperature=0.35):
    return ChatGroq(
        api_key=API_KEY,
        model="llama-3.1-8b-instant",
        temperature=temperature,
    )


def _save_upload(uploaded_file):
    suffix = Path(uploaded_file.name).suffix.lower()

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
        tmp_file.write(uploaded_file.read())
        return tmp_file.name


def _read_text_file(path):
    for encoding in ("utf-8", "utf-16", "latin-1"):
        try:
            with open(path, "r", encoding=encoding) as file:
                return file.read()
        except UnicodeDecodeError:
            continue

    raise ValueError("Could not read this file as text.")


def _load_csv(path, source_name):
    rows = []

    with open(path, "r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)

        if reader.fieldnames:
            for index, row in enumerate(reader, start=1):
                row_text = ", ".join(
                    f"{key}: {value}" for key, value in row.items() if value not in (None, "")
                )
                if row_text:
                    rows.append(f"Row {index}: {row_text}")
        else:
            file.seek(0)
            rows = [", ".join(row) for row in csv.reader(file)]

    return [
        Document(
            page_content="\n".join(rows),
            metadata={"source": source_name, "file_type": "csv"},
        )
    ]


def _load_docx(path, source_name):
    try:
        from docx import Document as DocxDocument
    except ImportError as exc:
        raise ImportError("Install python-docx to read .docx files.") from exc

    doc = DocxDocument(path)
    parts = [paragraph.text for paragraph in doc.paragraphs if paragraph.text.strip()]

    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                parts.append(" | ".join(cells))

    return [
        Document(
            page_content="\n".join(parts),
            metadata={"source": source_name, "file_type": "docx"},
        )
    ]


def _load_excel(path, source_name):
    try:
        import pandas as pd
    except ImportError as exc:
        raise ImportError("Install pandas and openpyxl to read Excel files.") from exc

    sheets = pd.read_excel(path, sheet_name=None, dtype=str).items()
    documents = []

    for sheet_name, frame in sheets:
        frame = frame.fillna("")
        rows = []

        for index, row in frame.iterrows():
            values = [
                f"{column}: {value}"
                for column, value in row.items()
                if str(value).strip()
            ]
            if values:
                rows.append(f"Row {index + 1}: " + ", ".join(values))

        if rows:
            documents.append(
                Document(
                    page_content=f"Sheet: {sheet_name}\n" + "\n".join(rows),
                    metadata={
                        "source": source_name,
                        "sheet": sheet_name,
                        "file_type": "excel",
                    },
                )
            )

    return documents


def _load_pptx(path, source_name):
    try:
        import importlib

        pptx_module = importlib.import_module("pptx")
        Presentation = pptx_module.Presentation
    except ImportError as exc:
        raise ImportError("Install python-pptx to read .pptx files.") from exc

    presentation = Presentation(path)
    documents = []

    for slide_number, slide in enumerate(presentation.slides, start=1):
        parts = []
        for shape in slide.shapes:
            if hasattr(shape, "text") and shape.text.strip():
                parts.append(shape.text.strip())

        if parts:
            documents.append(
                Document(
                    page_content="\n".join(parts),
                    metadata={
                        "source": source_name,
                        "slide": slide_number,
                        "file_type": "pptx",
                    },
                )
            )

    return documents


def _transcribe_media(path, source_name):
    try:
        from groq import Groq
    except ImportError as exc:
        raise ImportError("Install groq to summarize audio/video files.") from exc

    client = Groq(api_key=API_KEY)

    with open(path, "rb") as media_file:
        transcript = client.audio.transcriptions.create(
            file=(source_name, media_file.read()),
            model="whisper-large-v3",
            response_format="text",
        )

    if not str(transcript).strip():
        raise ValueError(f"No speech transcript could be created for {source_name}.")

    return [
        Document(
            page_content=f"Transcript for {source_name}:\n{transcript}",
            metadata={"source": source_name, "file_type": "media_transcript"},
        )
    ]


def _load_uploaded_file(uploaded_file):
    source_name = uploaded_file.name
    extension = Path(source_name).suffix.lower()
    temp_path = _save_upload(uploaded_file)

    try:
        if extension == ".pdf":
            from langchain_community.document_loaders import PyPDFLoader

            documents = PyPDFLoader(temp_path).load()
            for document in documents:
                document.metadata["source"] = source_name
            return documents

        if extension == ".csv":
            return _load_csv(temp_path, source_name)

        if extension == ".docx":
            return _load_docx(temp_path, source_name)

        if extension in {".xlsx", ".xls"}:
            return _load_excel(temp_path, source_name)

        if extension == ".pptx":
            return _load_pptx(temp_path, source_name)

        if extension in VIDEO_EXTENSIONS:
            return _transcribe_media(temp_path, source_name)

        text = _read_text_file(temp_path)
        return [
            Document(
                page_content=text,
                metadata={"source": source_name, "file_type": extension.lstrip(".") or "text"},
            )
        ]
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


def process_files(uploaded_files):
    if not uploaded_files:
        raise ValueError("Upload at least one file.")

    documents, processed_files = load_documents_from_files(uploaded_files)

    if not documents:
        raise ValueError("No readable content was found in the uploaded files.")

    return build_vectorstore(documents, processed_files)


def load_documents_from_files(uploaded_files):
    documents = []
    processed_files = []

    for uploaded_file in uploaded_files:
        loaded_documents = _load_uploaded_file(uploaded_file)
        documents.extend(loaded_documents)
        processed_files.append(uploaded_file.name)

    return documents, processed_files


def build_vectorstore(documents, processed_files=None):
    from langchain_community.vectorstores import FAISS
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    if not documents:
        raise ValueError("No readable content was found.")

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(documents)

    if not chunks:
        raise ValueError("No searchable text was created.")

    vectorstore = FAISS.from_documents(chunks, get_embeddings())
    processed_files = processed_files or sorted(
        {doc.metadata.get("source", "Context") for doc in documents}
    )

    return vectorstore, {
        "files": processed_files,
        "documents": len(documents),
        "chunks": len(chunks),
        "media_files": sum(
            1 for filename in processed_files if Path(filename).suffix.lower() in VIDEO_EXTENSIONS
        ),
    }


def process_document(uploaded_file):
    vectorstore= process_files([uploaded_file])
    return vectorstore


def extract_youtube_video_id(url):
    parsed = urlparse(url.strip())

    if parsed.hostname in {"youtube", "www.youtube"}:
        return parsed.path.strip("/")

    if parsed.hostname and "youtube.com" in parsed.hostname:
        if parsed.path == "/watch":
            return parse_qs(parsed.query).get("v", [None])[0]
        if parsed.path.startswith("/shorts/") or parsed.path.startswith("/embed/"):
            return parsed.path.split("/")[2]

    return None


from langchain.schema import Document
from langchain_core.documents import Document
from youtube_transcript_api import YouTubeTranscriptApi
from urllib.parse import urlparse, parse_qs


def extract_youtube_video_id(url):
    parsed_url = urlparse(url)

    if parsed_url.hostname == "youtube":
        return parsed_url.path[1:]

    if parsed_url.hostname in (
        "www.youtube.com",
        "youtube.com",
        "m.youtube.com",
    ):
        if parsed_url.path == "/watch":
            return parse_qs(parsed_url.query).get("v", [None])[0]

        if parsed_url.path.startswith("/shorts/"):
            return parsed_url.path.split("/")[2]

        if parsed_url.path.startswith("/embed/"):
            return parsed_url.path.split("/")[2]

    return None


def load_youtube_transcript(url):
    video_id = extract_youtube_video_id(url)

    if not video_id:
        raise ValueError("Invalid YouTube URL.")

    try:
        transcript_items = YouTubeTranscriptApi.get_transcript(
            video_id,
            languages=["en", "hi"]
        )

    except Exception as e:
        raise ValueError(f"Could not fetch transcript: {str(e)}")

    transcript = " ".join(
        [item["text"] for item in transcript_items if item["text"].strip()]
    )

    if not transcript.strip():
        raise ValueError("Transcript is empty.")

    return [
        Document(
            page_content=transcript,
            metadata={
                "source": f"YouTube: {video_id}",
                "url": url,
                "file_type": "youtube",
            },
        )
    ]

def process_context(uploaded_files=None, youtube_url=None):
    documents = []
    source_names = []

    if uploaded_files:
        file_documents, file_names = load_documents_from_files(uploaded_files)
        documents.extend(file_documents)
        source_names.extend(file_names)

    if youtube_url and youtube_url.strip():
        youtube_documents = load_youtube_transcript(youtube_url)
        documents.extend(youtube_documents)
        source_names.append(youtube_documents[0].metadata["source"])

    if not documents:
        return None, {"files": [], "documents": 0, "chunks": 0, "media_files": 0}

    return build_vectorstore(documents, source_names)


def ask_question(vectorstore, question, chat_history=""):
    return "".join(stream_answer(vectorstore, question, chat_history))


def _retrieve_relevant_context(vectorstore, question):
    if vectorstore is None:
        return "", False

    docs_with_scores = vectorstore.similarity_search_with_score(question, k=5)
    relevant_docs = [
        doc for doc, score in docs_with_scores if score <= RELEVANCE_DISTANCE_THRESHOLD
    ]

    if not relevant_docs and docs_with_scores:
        best_doc, best_score = docs_with_scores[0]
        if best_score <= 1.6:
            relevant_docs = [best_doc]

    context_blocks = []
    for index, doc in enumerate(relevant_docs, start=1):
        source = doc.metadata.get("source", "uploaded context")
        context_blocks.append(f"[Source {index}: {source}]\n{doc.page_content}")

    return "\n\n".join(context_blocks), bool(relevant_docs)


def stream_answer(vectorstore, question, chat_history=""):
    context, has_relevant_context = _retrieve_relevant_context(vectorstore, question)
    llm = get_llm(temperature=0.25 if has_relevant_context else 0.45)

    if has_relevant_context:
        prompt = f"""
You are a professional AI assistant.

Rules:
- Answer using the provided file or YouTube context.
- If a small amount of general explanation is needed for clarity, keep it secondary.
- Never mention retrieval, embeddings, vector databases, chunks, or backend logic.
- Keep the answer clear, useful, and conversational.

Conversation so far:
{chat_history}

Helpful context:
{context}

User:
{question}

Answer:
"""
    elif vectorstore is not None:
        prompt = f"""
You are a professional AI assistant.

Rules:
- Start with this exact sentence:
  **This information was not found in the uploaded context, but here is a general response based on my knowledge:**
- Then answer naturally using your general knowledge.
- Never mention retrieval, embeddings, vector databases, chunks, or backend logic.
- Keep the answer clear, useful, and conversational.

Conversation so far:
{chat_history}

User:
{question}

Answer:
"""
    else:
        prompt = f"""
You are a professional AI assistant.

Rules:
- Answer naturally using your general knowledge.
- Never mention retrieval, embeddings, vector databases, chunks, or backend logic.
- Keep the answer clear, useful, and conversational.

Conversation so far:
{chat_history}

User:
{question}

Answer:
"""

    for chunk in llm.stream(prompt):
        content = getattr(chunk, "content", "")
        if content:
            yield content
