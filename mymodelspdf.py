# import os
# import shutil
# import logging
# import fitz  # PyMuPDF
# from tqdm import tqdm
# from langchain.vectorstores import FAISS
# from langchain.schema import Document
# from langchain.chains import LLMChain
# from langchain.prompts import PromptTemplate
# from langchain_text_splitters import RecursiveCharacterTextSplitter
# from transformers import AutoTokenizer, AutoModelForSequenceClassification
# import torch
# import requests
# import re
# from langchain.llms.base import LLM
# from langchain.embeddings.base import Embeddings

# # === CONFIGURATION ===
# pdf_path = "summary_output.pdf"
# index_dir = "faiss_index"
# chunk_size = 800
# chunk_overlap = 150
# min_chunk_length = 120

# chat_api_url = "http://77.37.126.131:8080/v1/completions"
# embedding_api_url = "http://77.37.126.131:8082/v1/embeddings"
# api_key = "hf-1234567"

# chat_model_name = "NousResearch/Hermes-3-Llama-3.1-8B"
# embedding_model_name = "Qwen/Qwen3-Embedding-8B"
# reranker_model_name = "BAAI/bge-reranker-base"

# # === LOGGING SETUP ===
# logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
# device = torch.device("cpu")

# # === RERANKER SETUP ===
# tokenizer = AutoTokenizer.from_pretrained(reranker_model_name)
# reranker = AutoModelForSequenceClassification.from_pretrained(reranker_model_name).to(device)
# reranker.eval()

# # === CUSTOM LLM WRAPPER ===
# class CustomChatLLM(LLM):
#     def _call(self, prompt: str, stop=None):
#         headers = {
#             "Authorization": f"Bearer {api_key}",
#             "Content-Type": "application/json"
#         }
#         payload = {
#             "model": chat_model_name,
#             "prompt": prompt,
#             "max_tokens": 600,
#             "temperature": 0.2,
#             "stop": ["###", "<|end_of_text|>", "Sources:"]
#         }
#         response = requests.post(chat_api_url, json=payload, headers=headers)
#         if response.status_code != 200:
#             raise Exception(f"LLM API Error {response.status_code}: {response.text}")
#         try:
#             return response.json()["choices"][0]["text"].strip()
#         except Exception as e:
#             raise Exception(f"Failed to parse LLM response: {response.text}\nError: {e}")

#     @property
#     def _llm_type(self):
#         return "custom-chat-llm"

# # === CUSTOM EMBEDDING WRAPPER ===
# class CustomEmbeddingModel(Embeddings):
#     def embed_documents(self, texts):
#         return [self._embed(text) for text in texts]

#     def embed_query(self, text):
#         return self._embed(text)

#     def _embed(self, text):
#         logging.debug(f"Embedding: {text[:60]}...")
#         headers = {
#             "Authorization": f"Bearer {api_key}",
#             "Content-Type": "application/json"
#         }
#         payload = {
#             "model": embedding_model_name,
#             "input": text
#         }
#         try:
#             response = requests.post(embedding_api_url, json=payload, headers=headers, timeout=30)
#             response.raise_for_status()
#             return response.json()["data"][0]["embedding"]
#         except Exception as e:
#             logging.error(f"❌ Embedding error: {e}\nResponse: {response.text if response else 'None'}")
#             raise

# # === CLEAR FAISS INDEX IF EXISTS ===
# if os.path.exists(index_dir):
#     shutil.rmtree(index_dir)
#     logging.info(f"🗑️ Removed existing FAISS index at '{index_dir}'")

# # === FAISS INDEX CREATION ===
# logging.info(f"📄 Creating FAISS index from {pdf_path}")
# doc = fitz.open(pdf_path)
# documents = []
# for i, page in enumerate(tqdm(doc, desc="📖 Reading PDF pages")):
#     text = page.get_text("text")
#     if text.strip():
#         documents.append(Document(
#             page_content=text.replace("\n", " ").strip(),
#             metadata={
#                 "source": f"{pdf_path}_page_{i+1}",
#                 "page_number": i + 1,
#                 "document_title": os.path.basename(pdf_path),
#             }
#         ))
# doc.close()
# logging.info(f"✅ Loaded {len(documents)} non-empty pages.")

# logging.info("✂️ Splitting documents into chunks...")
# splitter = RecursiveCharacterTextSplitter(
#     chunk_size=chunk_size,
#     chunk_overlap=chunk_overlap,
#     separators=["\n\n", "\n", ".", " ", ""]
# )
# chunks = splitter.split_documents(documents)
# filtered_chunks = [c for c in chunks if len(c.page_content.strip()) >= min_chunk_length]
# logging.info(f"✅ Filtered down to {len(filtered_chunks)} chunks.")

# embedding_model = CustomEmbeddingModel()
# try:
#     _ = embedding_model._embed(filtered_chunks[0].page_content)
#     logging.info("✅ Embedding test passed.")
# except Exception as e:
#     logging.error("❌ Embedding test failed.")
#     raise

# logging.info("📌 Creating vectorstore from documents...")
# vectorstore = FAISS.from_documents(filtered_chunks, embedding_model)
# vectorstore.save_local(index_dir)
# logging.info(f"✅ FAISS index saved to '{index_dir}'")

# # === LOAD VECTORSTORE ===
# vectorstore = FAISS.load_local(index_dir, embedding_model, allow_dangerous_deserialization=True)
# retriever = vectorstore.as_retriever(search_kwargs={"k": 10})

# # === PROMPT SETUP ===
# prompt_template = """
# You are a helpful AI assistant. Based only on the document context below, answer the question clearly and concisely.

# Instructions:
# - Use ONLY the given context.
# - Do not guess or use outside knowledge.
# - If not found, say: "The document does not contain this information."

# Context:
# {context}

# Question:
# {question}

# Answer:
# """
# prompt = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
# llm = CustomChatLLM()
# qa_chain = LLMChain(llm=llm, prompt=prompt)

# # === RERANKING ===
# def rerank_chunks(query, docs, top_n=6):
#     if not docs:
#         return []
#     pairs = [(query, doc.page_content) for doc in docs]
#     with torch.no_grad():
#         inputs = tokenizer(
#             [q for q, c in pairs],
#             [c for q, c in pairs],
#             padding=True,
#             truncation=True,
#             return_tensors="pt"
#         )
#         inputs = {k: v.to(device) for k, v in inputs.items()}
#         scores = reranker(**inputs).logits.squeeze(-1)
#         top_indices = torch.topk(scores, k=min(top_n, len(scores))).indices.tolist()
#     return [docs[i] for i in top_indices]

# # === CLEAN OUTPUT ===
# def clean_output(text):
#     text = re.sub(r"<\|end_of_text\|>[:/]*", "", text)
#     text = re.sub(r"(\/\/)+", "", text)
#     text = re.sub(r"(The document does not contain information.*?)\s*(//)*", r"\1", text)
#     paragraphs = text.strip().split("\n\n")
#     return "\n\n".join(paragraphs[:2]) if len(paragraphs) > 2 else text.strip()

# # === MAIN QA FUNCTION ===
# def answer_query(query: str):
#     logging.info(f"🔍 Answering query: {query}")
#     retrieved = retriever.get_relevant_documents(query)
#     logging.info(f"🔗 Retrieved {len(retrieved)} relevant documents.")
#     reranked = rerank_chunks(query, retrieved, top_n=6)
#     logging.info(f"📊 Reranked and selected top {len(reranked)} chunks.")
    
#     context = "\n\n".join(
#         f"Source (Page {doc.metadata['page_number']}):\n{doc.page_content}"
#         for doc in reranked
#     )
#     raw_result = qa_chain.run({"context": context, "question": query})
#     result = clean_output(raw_result)
#     sources = [f"Page {doc.metadata['page_number']} ({doc.metadata['source']})" for doc in reranked]
#     return result, sources

# # === CLI ===
# if __name__ == "__main__":
#     print("\n📘 AI PDF Assistant is ready. Ask a question or type 'exit'\n")
#     while True:
#         try:
#             user_query = input("🔍 You: ").strip()
#             if user_query.lower() in {"exit", "quit", "q"}:
#                 print("👋 Exiting. Goodbye!")
#                 break
#             answer, source_list = answer_query(user_query)
#             print(f"\n✅ Answer:\n{answer}\n")
#             print("📄 Sources:")
#             for src in source_list:
#                 print(f" - {src}")
#         except Exception as e:
#             logging.exception("❌ Error occurred while answering query")
#             print("❌ An error occurred. See logs for details.")
#For folder
import os
import shutil
import logging
import fitz  # PyMuPDF
from tqdm import tqdm
from langchain.vectorstores import FAISS
from langchain.schema import Document
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import requests
import re
from langchain.llms.base import LLM
from langchain.embeddings.base import Embeddings

# === CONFIGURATION ===
pdf_folder = "pdfs"
index_dir = "faiss_index"
chunk_size = 800
chunk_overlap = 150
min_chunk_length = 0

chat_api_url = "http://77.37.126.131:8080/v1/completions"
embedding_api_url = "http://77.37.126.131:8082/v1/embeddings"
api_key = "hf-1234567"

chat_model_name = "NousResearch/Hermes-3-Llama-3.1-8B"
embedding_model_name = "Qwen/Qwen3-Embedding-8B"
reranker_model_name = "BAAI/bge-reranker-base"

# === LOGGING SETUP ===
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
device = torch.device("cpu")

# === RERANKER SETUP ===
tokenizer = AutoTokenizer.from_pretrained(reranker_model_name)
reranker = AutoModelForSequenceClassification.from_pretrained(reranker_model_name).to(device)
reranker.eval()

# === CUSTOM LLM WRAPPER ===
class CustomChatLLM(LLM):
    def _call(self, prompt: str, stop=None):
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }
        payload = {
            "model": chat_model_name,
            "prompt": prompt,
            "max_tokens": 600,
            "temperature": 0.2,
            "stop": ["###", "<|end_of_text|>", "Sources:"]
        }
        response = requests.post(chat_api_url, json=payload, headers=headers)
        if response.status_code != 200:
            raise Exception(f"LLM API Error {response.status_code}: {response.text}")
        try:
            return response.json()["choices"][0]["text"].strip()
        except Exception as e:
            raise Exception(f"Failed to parse LLM response: {response.text}\nError: {e}")

    @property
    def _llm_type(self):
        return "custom-chat-llm"

# === CUSTOM EMBEDDING WRAPPER ===
class CustomEmbeddingModel(Embeddings):
    def embed_documents(self, texts):
        return [self._embed(text) for text in texts]

    def embed_query(self, text):
        return self._embed(text)

    def _embed(self, text):
        logging.debug(f"Embedding: {text[:60]}...")
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }
        payload = {
            "model": embedding_model_name,
            "input": text
        }
        try:
            response = requests.post(embedding_api_url, json=payload, headers=headers, timeout=30)
            response.raise_for_status()
            return response.json()["data"][0]["embedding"]
        except Exception as e:
            logging.error(f"❌ Embedding error: {e}\nResponse: {response.text if response else 'None'}")
            raise

# === CLEAR FAISS INDEX IF EXISTS ===
if os.path.exists(index_dir):
    shutil.rmtree(index_dir)
    logging.info(f"🗑️ Removed existing FAISS index at '{index_dir}'")

# === LOAD & CHUNK PDFs ===
logging.info(f"📄 Creating FAISS index from PDFs in folder: {pdf_folder}")
documents = []
pdf_files = [f for f in os.listdir(pdf_folder) if f.endswith(".pdf")]

for pdf_file in tqdm(pdf_files, desc="📂 Processing PDFs"):
    full_path = os.path.join(pdf_folder, pdf_file)
    try:
        doc = fitz.open(full_path)
        for i, page in enumerate(doc):
            text = page.get_text("text")
            if text.strip():
                documents.append(Document(
                    page_content=text.replace("\n", " ").strip(),
                    metadata={
                        "source": f"{pdf_file}_page_{i+1}",
                        "page_number": i + 1,
                        "document_title": pdf_file,
                    }
                ))
        doc.close()
    except Exception as e:
        logging.warning(f"⚠️ Failed to process {pdf_file}: {e}")

logging.info(f"✅ Loaded {len(documents)} pages from {len(pdf_files)} PDFs.")

# === SPLIT INTO CHUNKS ===
splitter = RecursiveCharacterTextSplitter(
    chunk_size=chunk_size,
    chunk_overlap=chunk_overlap,
    separators=["\n\n", "\n", ".", " ", ""]
)
chunks = splitter.split_documents(documents)
filtered_chunks = [c for c in chunks if len(c.page_content.strip()) >= min_chunk_length]
logging.info(f"✅ Filtered down to {len(filtered_chunks)} valid chunks.")

embedding_model = CustomEmbeddingModel()
try:
    _ = embedding_model._embed(filtered_chunks[0].page_content)
    logging.info("✅ Embedding test passed.")
except Exception as e:
    logging.error("❌ Embedding test failed.")
    raise

vectorstore = FAISS.from_documents(filtered_chunks, embedding_model)
vectorstore.save_local(index_dir)
logging.info(f"✅ FAISS index saved to '{index_dir}'")

vectorstore = FAISS.load_local(index_dir, embedding_model, allow_dangerous_deserialization=True)
retriever = vectorstore.as_retriever(search_kwargs={"k": 10})

prompt_template = """
You are a helpful AI assistant. Based only on the document context below, answer the question clearly and concisely.

Instructions:
- Use ONLY the given context.
- Do not guess or use outside knowledge.
- If not found, say: "The document does not contain this information."

Context:
{context}

Question:
{question}

Answer:
"""
prompt = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
llm = CustomChatLLM()
qa_chain = LLMChain(llm=llm, prompt=prompt)

def rerank_chunks(query, docs, top_n=6):
    if not docs:
        return []
    pairs = [(query, doc.page_content) for doc in docs]
    with torch.no_grad():
        inputs = tokenizer(
            [q for q, c in pairs],
            [c for q, c in pairs],
            padding=True,
            truncation=True,
            return_tensors="pt"
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
        scores = reranker(**inputs).logits.squeeze(-1)
        top_indices = torch.topk(scores, k=min(top_n, len(scores))).indices.tolist()
    return [docs[i] for i in top_indices]

def clean_output(text):
    text = re.sub(r"<\|end_of_text\|>[:/]*", "", text)
    text = re.sub(r"(//)+", "", text)
    text = re.sub(r"(The document does not contain information.*?)\s*(//)*", r"\1", text)
    paragraphs = text.strip().split("\n\n")
    return "\n\n".join(paragraphs[:2]) if len(paragraphs) > 2 else text.strip()

def estimate_tokens(text: str, avg_chars_per_token=4):
    return len(text) // avg_chars_per_token

def summarize_chunk(doc, query):
    summary_prompt = f"""
Summarize the following content in relation to the question:

Question: {query}

Content:
{doc.page_content}

Summary:
"""
    return llm(summary_prompt)

def answer_query(query: str, token_threshold=6000):
    logging.info(f"🔍 Answering query: {query}")
    retrieved = retriever.get_relevant_documents(query)
    logging.info(f"🔗 Retrieved {len(retrieved)} relevant documents.")
    reranked = rerank_chunks(query, retrieved, top_n=10)
    logging.info(f"📊 Reranked and selected top {len(reranked)} chunks.")

    combined_text = "\n\n".join(doc.page_content for doc in reranked)
    estimated_tokens = estimate_tokens(combined_text)
    logging.info(f"🧮 Estimated token count: {estimated_tokens}")

    if estimated_tokens <= token_threshold:
        context = "\n\n".join(
            f"Source (Page {doc.metadata['page_number']}, {doc.metadata['document_title']}):\n{doc.page_content}"
            for doc in reranked
        )
        raw_result = qa_chain.run({"context": context, "question": query})
        result = clean_output(raw_result)
        sources = [f"{doc.metadata['document_title']} - Page {doc.metadata['page_number']}" for doc in reranked]
        return result, sources

    logging.info("⚠️ Context too long. Switching to summarization strategy...")

    summaries = []
    for doc in tqdm(reranked, desc="Summarizing"):
        try:
            summary = summarize_chunk(doc, query)
            summaries.append(f"Summary (Page {doc.metadata['page_number']} - {doc.metadata['document_title']}): {summary}")
        except Exception as e:
            logging.warning(f"⚠️ Failed to summarize chunk: {e}")

    combined_context = "\n\n".join(summaries)
    final_prompt = prompt.format(context=combined_context, question=query)
    raw_result = llm(final_prompt)
    result = clean_output(raw_result)
    sources = [f"{doc.metadata['document_title']} - Page {doc.metadata['page_number']}" for doc in reranked]
    return result, sources

if __name__ == "__main__":
    print("\n📘 AI PDF Assistant is ready. Ask a question or type 'exit'\n")
    while True:
        try:
            user_query = input("🔍 You: ").strip()
            if user_query.lower() in {"exit", "quit", "q"}:
                print("👋 Exiting. Goodbye!")
                break
            answer, source_list = answer_query(user_query)
            print(f"\n✅ Answer:\n{answer}\n")
            print("📄 Sources:")
            for src in source_list:
                print(f" - {src}")
        except Exception as e:
            logging.exception("❌ Error occurred while answering query")
            print("❌ An error occurred. See logs for details.")

# === MAIN QA FUNCTION ===
# def answer_query(query: str):
#     logging.info(f"🔍 Answering query: {query}")
#     retrieved = retriever.get_relevant_documents(query)
#     logging.info(f"🔗 Retrieved {len(retrieved)} relevant documents.")
#     reranked = rerank_chunks(query, retrieved, top_n=6)
#     logging.info(f"📊 Reranked and selected top {len(reranked)} chunks.")
    
#     context = "\n\n".join(
#         f"Source (Page {doc.metadata['page_number']}, {doc.metadata['document_title']}):\n{doc.page_content}"
#         for doc in reranked
#     )
#     raw_result = qa_chain.run({"context": context, "question": query})
#     result = clean_output(raw_result)
#     sources = [f"{doc.metadata['document_title']} - Page {doc.metadata['page_number']}" for doc in reranked]
#     return result, sources