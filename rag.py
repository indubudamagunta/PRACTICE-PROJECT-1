import logging
import os
from pathlib import Path
from urllib.parse import urlparse
from uuid import uuid4
from dotenv import load_dotenv
from groq import AuthenticationError
from langchain_chroma import Chroma
from langchain_community.document_loaders import WebBaseLoader, WikipediaLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from requests.exceptions import RequestException
from prompt import PROMPT_TEMPLATE

load_dotenv(override=True)

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
VECTORSTORE_DIR = Path(__file__).parent / "resources" / "vectorstore"
COLLECTION_NAME = "web_research_data"
RETRIEVER_K = 4

VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)

logger = logging.getLogger("PRACTICE_PROJECT-1.rag")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    )
    logger.addHandler(handler)
logger.setLevel(logging.INFO)
logger.propagate = False

llm = None
vector_store = None

def emit_log(message, level="info", log_callback=None, exc_info=False):
    log_method = getattr(logger, level.lower(), logger.info)
    log_method(message, exc_info=exc_info)
    if log_callback:
        log_callback(level.upper(), message)

def initialize_llm(log_callback=None):
    global llm
    if llm is not None:
        return llm
    api_key = os.getenv("GROQ_API_KEY","").strip()
    if not api_key:
        raise RuntimeError("Missing GROQ_API_KEY in .env.")
    emit_log("Initializing GROQ chat model.", log_callback = log_callback)
    llm = ChatGroq(
        model="openai/gpt-oss-120b",    
        temperature = 0.2,
        max_tokens = 600,
    )
    return llm

def initialize_vector_store(log_callback=None):
    global vector_store
    if vector_store is not None:
        return vector_store
    emit_log(f"Intializing Chroma vector store at {VECTORSTORE_DIR}.",
             log_callback=log_callback,
    )
    embedding_function = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=str(VECTORSTORE_DIR),
        embedding_function=embedding_function,
    )
    return vector_store

def get_indexed_document_count(log_callback=None):
    store = initialize_vector_store(log_callback = log_callback)
    try:
        return store._collection.count()
    except Exception:
        emit_log("Could not determine indexed document count.",
                 level = "warning",
                 log_callback=log_callback,
                 exc_info=True,
        )
        return 0

def load_documents_from_url(url, log_callback=None):
    parsed = urlparse(url)
    domain = parsed.netloc.lower()
    try:
        if "wikipedia.org" in domain:
            page_title = url.split("/")[-1].replace("_", " ")
            emit_log(f"Using WikipediaLoader for'{page_title}'.",
                     log_callback=log_callback,
            )
            return WikipediaLoader(query=page_title).load()

        emit_log(f"Using WebBaseLoader for {url}.", log_callback = log_callback)
        loader = WebBaseLoader(
            web_paths = [url],
            header_template = {
                "User-Agent":(
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/92.0.4515.131 Safari/537.36"
                )
            },
        )
        return loader.load()
    except RequestException as exc:
        raise RuntimeError(f"Could not fecth '{url}'. Check your internet connection or DNS settings."
        )from exc
    except Exception as exc:
        raise RuntimeError(f"Failed to load '{url}': {exc}") from exc

def process_urls(urls, log_callback=None):
    store = initialize_vector_store(log_callback=log_callback)
    emit_log(f"Received {len(urls)} URL(s) for processing.", log_callback=log_callback)

    all_docs = []
    failed_urls = []

    for url in urls:
        yield f"Loading: {url}"
        emit_log(f"Loading URL: {url}", log_callback=log_callback)

        try:
            docs = load_documents_from_url(url, log_callback=log_callback)
        except RuntimeError as exc:
            failed_urls.append(url)
            emit_log(str(exc),level="warning", log_callback=log_callback)
            yield f"Skipped: {url}"
            continue

        if not docs:
            failed_urls.append(url)
            emit_log(
                f"No documents were extracted from '{url}'.",
                level="warning",
                log_callback=log_callback,
            )
            yield f"No content found: {url}"
            continue
        
        for doc in docs:
            doc.metadata["source"] = url

        all_docs.extend(docs)
        emit_log(
            f"Loaded {len(docs)} document(s) from {url}.",
            log_callback=log_callback,
        )

    if not all_docs:
        raise RuntimeError("No content could be loaded from the provided URLs.")
    
    yield "Splitting text..."
    emit_log(
        f"Splitting {len(all_docs)} document(s) into chunks.",
        log_callback=log_callback,
    )

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap = CHUNK_OVERLAP,
    )
    split_docs = text_splitter.split_documents(all_docs)

    if not split_docs:
        raise RuntimeError("The loaded pages did not produce any indexable text chunks.")
    
    yield "Resetting vector store..."
    emit_log("Resetting the existing vector store collection.", log_callback=log_callback)
    store.reset_collection()

    yield "Adding documents to vector database..."
    emit_log(
        f"Adding {len(split_docs)} chunk(s)to the vector store.",
        log_callback=log_callback,
    )
    try:
        ids = [str(uuid4()) for _ in split_docs]
        store.add_documents(split_docs, ids=ids) # Use the official 'add_documents' method
    except Exception as exc:
        emit_log(
            "Vector store update failed.",
            level="error",
            log_callback=log_callback,
            exc_info=True,
        )
        raise RuntimeError(f"Failed to index documents: {exc}") from exc
    
    indexed_count = get_indexed_document_count(log_callback=log_callback)
    if failed_urls:
        emit_log(
            f"Completed with {len(failed_urls)} skipped URL(s).",
            level="warning",
            log_callback=log_callback,
        )
    emit_log(
        f"Processing complete. Indexed chunks availabe: {indexed_count}.",
        log_callback=log_callback,
    )
    yield "Processing completed."

def generate_answer(query, log_callback=None):
    store = initialize_vector_store(log_callback=log_callback)
    model = initialize_llm(log_callback=log_callback)

    indexed_count = get_indexed_document_count(log_callback=log_callback)
    if indexed_count == 0:
        raise RuntimeError("No indexed content available. Process URLs first.")
    
    emit_log(f"Running retrieval for query: {query}", log_callback=log_callback)
    retriever = store.as_retriever(search_kwargs={"k": RETRIEVER_K})

    try:
        retrieved_docs = retriever.invoke(query)
    except Exception as exc:
        emit_log(
            "Retriever execution failed.",
            level="error",
            log_callback=log_callback,
            exc_info=True,
        )
        raise RuntimeError(f"Failed to retrieve relevant documents: {exc}") from exc
    
    if not retrieved_docs:
        emit_log("Retriever returned no matching chunks.", log_callback=log_callback)
        return "The information is not available in the provided sources.", ""
    
    context = "\n\n".join(doc.page_content for doc in retrieved_docs)
    prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)

    emit_log(
        f"Sending {len(retrieved_docs)} retrieved chunk(s) to the LLM.",
        log_callback=log_callback,
    )

    try:
        response = (prompt | model).invoke({"context": context, "question": query})
    except AuthenticationError as exc:
        raise RuntimeError(
            "Groq authentication failed. Update GROQ_API_KEY in .env with a valid key."
        ) from exc
    except Exception as exc:
        emit_log(
            "LLM invocation failed.",
            level="error",
            log_callback=log_callback,
            exc_info=True,
        )
        raise RuntimeError(f"Failed to generate an answer: {exc}") from exc
    
    sources = sorted({doc.metadata.get("source", "") for doc in retrieved_docs if doc.metadata.get("source")})
    emit_log("Answer generation completed successfully.", log_callback=log_callback)
    return response.content, "\n".join(sources)