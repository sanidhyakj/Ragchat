import os
from langchain_community.llms import Ollama
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.schema import Document
from langchain.chains import RetrievalQA
from langchain_text_splitters import RecursiveCharacterTextSplitter

# === STEP 1: Create test document ===
os.makedirs("data", exist_ok=True)
test_text = """This is a test document for RAG.
Retrieval-Augmented Generation (RAG) combines retrieval with language generation.
It finds relevant content and uses that as grounding for LLM output.
This increases factual correctness in responses."""
test_path = "data/test_doc.txt"
with open(test_path, "w", encoding="utf-8") as f:
    f.write(test_text)

# === STEP 2: Load local embedding model ===
embedding_model = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")

# === STEP 3: Load and split document ===
documents = []
for file in os.listdir("data"):
    if file.endswith(".txt"):
        with open(os.path.join("data", file), "r", encoding="utf-8") as f:
            content = f.read()
        documents.append(Document(page_content=content, metadata={"source": file}))

splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(documents)

# === STEP 4: Create vector database ===
vectorstore = FAISS.from_documents(chunks, embedding_model)

# === STEP 5: Use Ollama local LLM ===
llm = Ollama(model="llama3")  # Or mistral, codellama, etc.

# === STEP 6: Build QA chain ===
qa = RetrievalQA.from_chain_type(llm=llm, retriever=vectorstore.as_retriever())

# === STEP 7: Ask questions ===
queries = [
    "What is this document about?",
    "Explain RAG in simple terms.",
    "How does retrieval help language models?"
]

for q in queries:
    print("\n" + "=" * 60)
    print("🔍 Query:", q)
    answer = qa.run(q)
    print("✅ Answer:", answer)

# === Summary ===
print(f"""
📌 LOCAL RAG CONFIGURATION
- Embedding: BAAI/bge-small-en-v1.5 (no API needed)
- LLM: llama3 via Ollama (fully local)
- Vector DB: FAISS
""")
