# === pdf.py ===
import os
import shutil
import logging
import fitz  # PyMuPDF
from tqdm import tqdm
from langchain_ollama import OllamaLLM
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
from langchain.schema import Document
from langchain_core.runnables import RunnableSequence
from langchain.prompts import PromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

# === CONFIG ===
pdf_path = "summary_output.pdf"
index_dir = "faiss_index"
embedding_model_name = "BAAI/bge-small-en-v1.5"
reranker_model_name = "BAAI/bge-reranker-base"
llm_model_name = "llama3"

chunk_size = 600
chunk_overlap = 100
min_chunk_length = 100

# === LOGGING ===
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# === STEP 0: Clear Previous Index ===
if os.path.exists(index_dir):
    shutil.rmtree(index_dir)
    logging.info(f"Deleted existing FAISS index at {index_dir}")

logging.info(f"Creating FAISS index from {pdf_path}")
doc = fitz.open(pdf_path)
documents = []
for i, page in enumerate(tqdm(doc, desc="Reading pages")):
    text = page.get_text("text")
    if text.strip():
        documents.append(Document(
            page_content=text.replace("\n", " ").strip(),
            metadata={
                "source": f"{pdf_path}_page_{i+1}",
                "page_number": i + 1,
                "document_title": os.path.basename(pdf_path),
            }
        ))
doc.close()
logging.info(f"Loaded {len(documents)} non-empty pages.")

splitter = RecursiveCharacterTextSplitter(
    chunk_size=chunk_size,
    chunk_overlap=chunk_overlap,
    separators=["\n\n", "\n", ".", " ", ""]
)
chunks = splitter.split_documents(documents)
filtered_chunks = [c for c in chunks if len(c.page_content.strip()) >= min_chunk_length]
logging.info(f"Total chunks after filtering: {len(filtered_chunks)}")

embedding_model = HuggingFaceEmbeddings(model_name=embedding_model_name)
vectorstore = FAISS.from_documents(filtered_chunks, embedding_model)
vectorstore.save_local(index_dir)
logging.info(f"FAISS index saved at: {index_dir}")

# === Load Components ===
embedding_model = HuggingFaceEmbeddings(model_name=embedding_model_name)
vectorstore = FAISS.load_local(index_dir, embedding_model, allow_dangerous_deserialization=True)
retriever = vectorstore.as_retriever(search_kwargs={"k": 10})

prompt_template = """
You are an intelligent and helpful AI assistant trained to answer questions based solely on the provided document context.

Instructions:
- Use ONLY the context below to formulate your answer.
- Provide a detailed and complete explanation, including definitions, key points, and examples if available.
- Avoid guessing or using external knowledge.
- If the answer is not present in the context, respond with: "I don't know" or "The document does not contain this information."

Context:
{context}

Question:
{question}

Comprehensive Answer:
"""
prompt = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
llm = OllamaLLM(model=llm_model_name)
qa_chain = prompt | llm  # Use RunnableSequence instead of deprecated LLMChain

tokenizer = AutoTokenizer.from_pretrained(reranker_model_name)
reranker = AutoModelForSequenceClassification.from_pretrained(reranker_model_name)
reranker.eval()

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
        scores = reranker(**inputs).logits.squeeze(-1)
        top_indices = torch.topk(scores, k=min(top_n, len(scores))).indices.tolist()
    return [docs[i] for i in top_indices]

def answer_query(query: str):
    try:
        retrieved = retriever.invoke(query)  # Use .invoke() instead of deprecated .get_relevant_documents()
        reranked = rerank_chunks(query, retrieved, top_n=6)

        context = "\n\n".join(
            f"Source (Page {doc.metadata['page_number']}):\n{doc.page_content}"
            for doc in reranked
        )
        result = qa_chain.invoke({"context": context, "question": query})
        sources = [f"Page {doc.metadata['page_number']} ({doc.metadata['source']})" for doc in reranked]
        return result, sources
    except Exception as e:
        logging.error("Error in answer_query", exc_info=True)
        raise e

# === CLI interface for debugging ===
if __name__ == "__main__":
    print("\n📘 PDF loaded and indexed. Ask your question. Type 'exit' to quit.\n")
    while True:
        try:
            user_query = input("🔍 You: ").strip()
            if user_query.lower() in ["exit", "quit", "q"]:
                print("👋 Exiting.")
                break

            answer, sources = answer_query(user_query)
            print("\n✅ Answer:", answer)
            print("\n📄 Sources:")
            for src in sources:
                print(f" - {src}")
        except Exception as e:
            logging.error("❌ Error occurred:", exc_info=True)
            print("❌ An error occurred. Check logs.")
