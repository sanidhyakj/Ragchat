import os
import shutil
import logging
import fitz  # PyMuPDF
import time
from tqdm import tqdm
from langchain_community.vectorstores import FAISS
from langchain.schema import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import requests
from langchain.embeddings.base import Embeddings
import threading
from typing import List
import json
# === CONFIG LOAD ===
with open("config_load.json", "r") as f:
    config = json.load(f)


# === CONFIGURATION ===
pdf_folder = config["pdf_folder"]
index_dir = config["index_dir"]
processed_file = config["processed_file"]
chunk_size = config["chunk_size"]
chunk_overlap = config["chunk_overlap"]
min_chunk_length = config["min_chunk_length"]
# API Configuration
embedding_api_url = config["embedding_api_url"]
api_key = config["api_key"]
embedding_model_name = config["embedding_model_name"]
reranker_model_name = config["reranker_model_name"]

# Retry and timeout settings
MAX_RETRIES = config["max_retries"]
INITIAL_TIMEOUT = config["initial_timeout"]
BACKOFF_FACTOR = config["backoff_factor"]
BATCH_SIZE = config["batch_size"]

# === LOGGING SETUP ===
logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("indexing.log"),
        logging.StreamHandler()
    ]
)
device = torch.device("cpu")

# === RERANKER SETUP ===
try:
    tokenizer = AutoTokenizer.from_pretrained(reranker_model_name)
    reranker = AutoModelForSequenceClassification.from_pretrained(reranker_model_name).to(device)
    reranker.eval()
    logging.info("✅ Reranker model loaded successfully")
except Exception as e:
    logging.warning(f" Failed to load reranker model: {e}")
    tokenizer = None
    reranker = None

# === CUSTOM EMBEDDING WRAPPER ===
class CustomEmbeddingModel(Embeddings):
    """
    Custom wrapper around an external embedding API.
    Handles batching, retries, and session management for embedding documents.
    """
    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        })
        self._lock = threading.Lock()

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """
        Embed multiple texts using external embedding API in batches.

        Args:
            texts (List[str]): List of input texts.

        Returns:
            List[List[float]]: Corresponding embeddings.
        """
        embeddings = []
        total_batches = (len(texts) + BATCH_SIZE - 1) // BATCH_SIZE

        for i in tqdm(range(0, len(texts), BATCH_SIZE), desc="Embedding batches", total=total_batches):
            batch = texts[i:i + BATCH_SIZE]
            try:
                start = time.time()
                batch_embeddings = self._embed_with_retry(batch)
                duration = time.time() - start
                logging.info(f"Embedded batch {i // BATCH_SIZE + 1}/{total_batches} ({len(batch)} texts) in {duration:.2f}s")
                embeddings.extend(batch_embeddings)
            except Exception as e:
                logging.error(f"❌ Failed to embed batch starting at index {i}: {e}")
                raise
        return embeddings

    def embed_query(self, text: str) -> List[float]:
        """
        Embed a single query string.

        Args:
            text (str): Input text.

        Returns:
            List[float]: Embedding vector.
        """
        return self._embed_with_retry([text])[0]

    def _embed_with_retry(self, texts: List[str], max_retries: int = MAX_RETRIES) -> List[List[float]]:
        """
        Retry wrapper for the embedding request.

        Args:
            texts (List[str]): Input texts.
            max_retries (int): Max retry attempts.

        Returns:
            List[List[float]]: Embedding vectors.
        """
        for attempt in range(max_retries):
            try:
                return self._embed(texts, timeout=INITIAL_TIMEOUT * (BACKOFF_FACTOR ** attempt))
            except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as e:
                if attempt == max_retries - 1:
                    logging.error(f"❌ Failed to embed after {max_retries} attempts: {e}")
                    raise
                wait_time = BACKOFF_FACTOR ** attempt
                logging.warning(f" Retry {attempt + 1} in {wait_time}s due to error: {e}")
                time.sleep(wait_time)
            except Exception as e:
                logging.error(f"❌ Embedding error (non-retryable): {e}")
                raise

    def _embed(self, texts: List[str], timeout: int = INITIAL_TIMEOUT) -> List[List[float]]:
        """
        Call the embedding API to get embeddings.

        Args:
            texts (List[str]): Input texts.
            timeout (int): Timeout in seconds.

        Returns:
            List[List[float]]: Embedding vectors.
        """
        with self._lock:
            logging.debug(f"Embedding {len(texts)} texts...")
            payload = {
                "model": embedding_model_name,
                "input": texts
            }
            response = None
            try:
                response = self.session.post(
                    embedding_api_url,
                    json=payload,
                    timeout=timeout
                )
                response.raise_for_status()
                result = response.json()
                if "data" not in result or not result["data"]:
                    raise ValueError("Invalid response format: missing 'data'")
                return [item["embedding"] for item in result["data"]]
            except Exception as e:
                response_text = "None"
                if response is not None:
                    try:
                        response_text = response.text
                    except:
                        response_text = "Could not read response"
                logging.error(f"❌ Embedding request failed: {e}\nResponse: {response_text}")
                raise

# === UTILITY FUNCTIONS ===
def load_processed_files() -> set:
    """
    Load names of already processed PDF files.

    Returns:
        set: Set of processed PDF filenames.
    """
    if os.path.exists(processed_file):
        with open(processed_file, "r") as f:
            return set(line.strip() for line in f if line.strip())
    return set()

def save_processed_files(processed_pdfs: set):
    """
    Save names of processed PDF files to file.

    Args:
        processed_pdfs (set): Set of processed filenames.
    """
    with open(processed_file, "w") as f:
        f.write("\n".join(sorted(processed_pdfs)))

def extract_text_from_pdf(pdf_path: str) -> List[Document]:
    """
    Extract text from a PDF and return it as a list of LangChain Document objects.

    Args:
        pdf_path (str): Path to the PDF file.

    Returns:
        List[Document]: Extracted documents with metadata.
    """
    documents = []
    pdf_name = os.path.basename(pdf_path)
    try:
        doc = fitz.open(pdf_path)
        for i, page in enumerate(doc):
            text = page.get_text("text")
            if text.strip():
                documents.append(Document(
                    page_content=text.replace("\n", " ").strip(),
                    metadata={
                        "source": f"{pdf_name}_page_{i+1}",
                        "page_number": i + 1,
                        "document_title": pdf_name,
                    }
                ))
        doc.close()
        logging.info(f"✅ Extracted {len(documents)} pages from {pdf_name}")
    except Exception as e:
        logging.error(f"❌ Failed to process {pdf_name}: {e}")
    return documents

# === MAIN LOGIC ===
def main():
    """
    Main pipeline for indexing PDFs into a FAISS vector store.
    - Loads existing index or creates new one
    - Extracts documents
    - Chunks, embeds and adds to index
    """
    embedding_model = CustomEmbeddingModel()

    if os.path.exists(index_dir):
        logging.info(" Loading existing FAISS index...")
        try:
            vectorstore = FAISS.load_local(index_dir, embedding_model, allow_dangerous_deserialization=True)
            logging.info("✅ Existing FAISS index loaded successfully")
        except Exception as e:
            logging.error(f"❌ Failed to load existing index: {e}")
            vectorstore = None
    else:
        logging.info("Creating new FAISS index")
        vectorstore = None

    processed_pdfs = load_processed_files()

    if not os.path.exists(pdf_folder):
        logging.error(f"❌ PDF folder '{pdf_folder}' does not exist")
        return

    all_pdf_files = [f for f in os.listdir(pdf_folder) if f.endswith(".pdf")]
    new_pdf_files = [f for f in all_pdf_files if f not in processed_pdfs]

    if not new_pdf_files:
        logging.info("✅ No new PDFs found. Index is up to date.")
        return

    logging.info(f" Found {len(new_pdf_files)} new PDFs to process")

    all_documents = []
    successfully_processed = set()

    for pdf_file in tqdm(new_pdf_files, desc="Processing PDFs"):
        full_path = os.path.join(pdf_folder, pdf_file)
        documents = extract_text_from_pdf(full_path)
        if documents:
            all_documents.extend(documents)
            successfully_processed.add(pdf_file)

    if not all_documents:
        logging.warning(" No valid documents were extracted from new PDFs")
        return

    logging.info(f"✅ Loaded {len(all_documents)} pages from {len(successfully_processed)} PDFs")

    logging.info(" Splitting documents into chunks...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " ", ""]
    )

    chunks = splitter.split_documents(all_documents)
    valid_chunks = [c for c in chunks if len(c.page_content.strip()) >= min_chunk_length]

    for i, chunk in enumerate(valid_chunks, start=1):
        snippet = chunk.page_content[:75].replace("\n", " ").strip()
        logging.debug(f" Chunk {i} loaded: {snippet}...")

    logging.info(f"✅ Created {len(valid_chunks)} valid chunks")

    logging.info(" Testing embedding connection...")
    try:
        test_embedding = embedding_model.embed_query("Test embedding")
        logging.info(f"✅ Embedding test passed (dimension: {len(test_embedding)})")
    except Exception as e:
        logging.error(f"❌ Embedding test failed: {e}")
        return

    try:
        if vectorstore is None:
            logging.info(" Creating new vectorstore...")
            vectorstore = FAISS.from_documents(valid_chunks, embedding_model)
        else:
            logging.info(" Adding new documents to existing vectorstore...")
            vectorstore.add_documents(valid_chunks)

        vectorstore.save_local(index_dir)
        logging.info(f"✅ FAISS index saved to '{index_dir}'")

        processed_pdfs.update(successfully_processed)
        save_processed_files(processed_pdfs)

        logging.info(f"✅ Successfully processed {len(successfully_processed)} new PDFs")
        logging.info(f" Total documents in index: {len(processed_pdfs)} PDFs")

    except Exception as e:
        logging.error(f"❌ Failed to create/update vectorstore: {e}")
        raise

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logging.info(" Process interrupted by user")
    except Exception as e:
        logging.error(f"❌ Fatal error: {e}")
        raise
