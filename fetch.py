import logging
import re
import torch
from tqdm import tqdm
import requests
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from langchain.vectorstores import FAISS
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain.llms.base import LLM

import json
# Load configuration
with open("config_fetch.json", "r") as f:
    config = json.load(f)


token_threshold = config["token_threshold"]

# === CONFIGURATION ===
index_dir = config["index_dir"]
chat_api_url = config["chat_api_url"]
api_key = config["api_key"]
chat_model_name = config["chat_model_name"]
reranker_model_name = config["reranker_model_name"]


# === LOGGING ===
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
device = torch.device(config["device"])

# === LLM CLASS ===
class CustomChatLLM(LLM):
    """
    Custom LLM wrapper to send prompts to a remote inference API endpoint.
    """
    def _call(self, prompt: str, stop=None):
        """
        Send a prompt to the remote LLM API and return the response text.

        Args:
            prompt (str): The input prompt to send.
            stop (list, optional): Stop sequences (not used here).

        Returns:
            str: The generated response text from the LLM.
        """
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        payload = {
            "model": chat_model_name,
            "prompt": prompt,
            "max_tokens": config["max_tokens"],
            "temperature": config["temperature"],
            "stop": ["###", "<|end_of_text|>", "Sources:"]
        }
        response = requests.post(chat_api_url, json=payload, headers=headers)
        if response.status_code != 200:
            raise Exception(f"LLM API Error {response.status_code}: {response.text}")
        return response.json()["choices"][0]["text"].strip()

    @property
    def _llm_type(self):
        return "custom-chat-llm"

# === PROMPT ===
prompt_template = """
You are a knowledgeable AI assistant. Using ONLY the document context below, provide a complete, well-explained, and structured answer to the question.

Instructions:
- Do NOT use outside knowledge.
- Include **all relevant points** in a clear and detailed manner.
- Use bullet points or numbering for multiple points.
- If needed, explain background, definitions, or reasoning step-by-step.
- If the answer cannot be found in the context, respond: "The document does not contain this information."

Context:
{context}

Question:
{question}

Answer:
"""

prompt = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
llm = CustomChatLLM()
qa_chain = LLMChain(llm=llm, prompt=prompt)

# === LOAD FAISS INDEX ===
from loading import CustomEmbeddingModel
embedding_model = CustomEmbeddingModel()
vectorstore = FAISS.load_local(index_dir, embedding_model, allow_dangerous_deserialization=True)
retriever = vectorstore.as_retriever(search_kwargs={"k": config["retriever_top_k"]})

# === RERANKER ===
tokenizer = AutoTokenizer.from_pretrained(reranker_model_name)
reranker = AutoModelForSequenceClassification.from_pretrained(reranker_model_name).to(device)
reranker.eval()

# === RERANKING FUNCTION ===
def rerank_chunks(query, docs, top_n=config["reranker_top_n"]):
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

# === CLEANING & TOKEN UTILITIES ===
def clean_output(text):
    """
    Clean up unnecessary tokens or artifacts from LLM output.

    Args:
        text (str): The raw LLM output.

    Returns:
        str: Cleaned output text.
    """
    text = re.sub(r"<\|end_of_text\|>[:/]*", "", text)
    text = re.sub(r"(//)+", "", text)
    text = re.sub(r"(The document does not contain information.*?)\s*(//)*", r"\1", text)
    return text.strip()

def estimate_tokens(text: str, tokenizer) -> int:
    """
    Estimate the number of tokens in a text using a tokenizer.

    Args:
        text (str): Input string.
        tokenizer: HuggingFace tokenizer object.

    Returns:
        int: Estimated token count.
    """
    try:
        encoded = tokenizer(text, return_tensors="pt", truncation=False)
        return encoded["input_ids"].shape[1]
    except Exception as e:
        logging.warning(f" Token estimation failed. Fallback: {e}")
        return len(text) // 4  # Rough estimate: 1 token ~ 4 characters

# === SUMMARIZATION HELPERS ===
def summarize_chunk(doc, query):
    """
    Generate a query-specific summary of a single document chunk.

    Args:
        doc (Document): A document chunk.
        query (str): The user query.

    Returns:
        str: Summary text relevant to the query.
    """
    summary_prompt = f"""
Summarize the following content in relation to the question.

Question: {query}

Content:
{doc.page_content}

Summary:
"""
    return llm(summary_prompt)

# === HIERARCHICAL SUMMARIZATION ===
def hierarchical_summarization(query: str, docs, batch_size=2, final_chunk_count=2):
    """
    Perform multi-stage hierarchical summarization of documents based on query relevance.

    Args:
        query (str): User query.
        docs (List[Document]): List of documents to summarize.
        batch_size (int): Number of chunks to group in each summarization stage.
        final_chunk_count (int): Number of chunks to reduce down to.

    Returns:
        Tuple[str, List[str]]: Final answer and list of document sources.
    """
    def summarize_group(group):
        combined = "\n\n".join(doc.page_content for doc in group)
        summary_prompt = f"""
Summarize the following content in relation to the question.

Question: {query}

Content:
{combined}

Summary:
"""
        return llm(summary_prompt)

    logging.info(" Starting hierarchical summarization...")
    current_level = docs
    sources = sorted(set(f"{doc.metadata['document_title']} - Page {doc.metadata['page_number']}" for doc in docs))

    while len(current_level) > final_chunk_count:
        next_level = []
        for i in tqdm(range(0, len(current_level), batch_size), desc=f"Summarizing {len(current_level)} chunks ➜ {len(current_level)//batch_size}"):
            group = current_level[i:i+batch_size]
            try:
                if all(isinstance(item, str) for item in group):
                    combined_content = "\n\n".join(group)
                else:
                    combined_content = "\n\n".join(doc.page_content for doc in group)
                summary_prompt = f"""
Summarize the following content in relation to the question.

Question: {query}

Content:
{combined_content}

Summary:
"""
                summary = llm(summary_prompt)
                next_level.append(summary)
            except Exception as e:
                logging.warning(f" Failed to summarize group starting at chunk {i}: {e}")
        current_level = next_level

    combined_context = "\n\n".join(current_level if isinstance(current_level[0], str) else [doc.page_content for doc in current_level])
    final_prompt = prompt.format(context=combined_context, question=query)
    raw_result = llm(final_prompt)
    print("\nRaw Output:\n", raw_result)
    result = clean_output(raw_result)
    return result, sources

# === MAIN QA FUNCTION ===
def answer_query(query: str):
    """
    Main function to answer a user query using retrieved documents, reranking, and summarization strategies.

    Args:
        query (str): The user question.

    Returns:
        Tuple[str, List[str]]: Final answer and list of source documents.
    """
    logging.info(f" Answering query: {query}")
    retrieved = retriever.get_relevant_documents(query)
    logging.info(f" Retrieved {len(retrieved)} relevant documents.")
    reranked = rerank_chunks(query, retrieved, top_n=10)
    logging.info(f" Reranked and selected top {len(reranked)} chunks.")

    combined_text = "\n\n".join(doc.page_content for doc in reranked)
    estimated_tokens = estimate_tokens(combined_text, tokenizer)
    logging.info(f" True token count: {estimated_tokens}")

    if estimated_tokens <= token_threshold:
        logging.info("✅ Within token limit. Using direct context...")
        final_prompt = prompt.format(context=combined_text, question=query)
        raw_result = llm(final_prompt)
        print("\n Raw Output:\n", raw_result)
        result = clean_output(raw_result)
        sources = sorted(set(f"{doc.metadata['document_title']} - Page {doc.metadata['page_number']}" for doc in reranked))
        return result, sources

    print(f"\n Token count ({estimated_tokens}) exceeds threshold ({token_threshold}).")
    print("Choose summarization strategy:")
    print("1 - map_reduce (summarize each chunk and combine)")
    print("2 - refine (incrementally build the answer)")
    print("3 - hierarchical (multi-stage summarization)")

    mode = ""
    while mode not in {"1", "2", "3"}:
        mode = input("Enter 1, 2 or 3: ").strip()
        if mode not in {"1", "2", "3"}:
            print("❌ Invalid input. Please enter 1, 2 or 3.")

    if mode == "2":
        logging.info(" Using refine strategy...")
        context = ""
        for i, doc in enumerate(tqdm(reranked, desc="Refining")):
            text = f"Source (Page {doc.metadata['page_number']}, {doc.metadata['document_title']}):\n{doc.page_content}"
            try:
                if i == 0:
                    context = summarize_chunk(doc, query)
                else:
                    refine_prompt = f"""
You have a current summary based on earlier content.

Previous summary:
{context}

New content:
{text}

Update the summary to include new insights from the new content.

Refined Summary:
"""
                    context = llm(refine_prompt)
            except Exception as e:
                logging.warning(f" Failed to refine chunk {i}: {e}")
        raw_result = qa_chain.run({"context": context, "question": query})
        print("\n Raw Output:\n", raw_result)
        result = clean_output(raw_result)
        sources = sorted(set(f"{doc.metadata['document_title']} - Page {doc.metadata['page_number']}" for doc in reranked))
        return result, sources

    elif mode == "3":
        logging.info(" Using hierarchical strategy...")
        result, sources = hierarchical_summarization(query, reranked)
        return result, sources

    elif mode == "1":
        logging.info(" Using map-reduce strategy...")
        summaries = []
        for i, doc in enumerate(tqdm(reranked, desc="Summarizing")):
            try:
                summary = summarize_chunk(doc, query)
                summaries.append(summary)
            except Exception as e:
                logging.warning(f" Failed to summarize chunk {i}: {e}")
        combined_context = "\n\n".join(summaries)
        final_prompt = prompt.format(context=combined_context, question=query)
        raw_result = llm(final_prompt)
        print("\n Raw Output:\n", raw_result)
        result = clean_output(raw_result)
        sources = sorted(set(f"{doc.metadata['document_title']} - Page {doc.metadata['page_number']}" for doc in reranked))
        return result, sources

# === CLI INTERFACE ===
if __name__ == "__main__":
    print("\n AI PDF Assistant is ready. Ask a question or type 'exit'\n")
    while True:
        try:
            user_query = input(" You: ").strip()
            if user_query.lower() in {"exit", "quit", "q"}:
                print("Exiting. Goodbye!")
                break
            answer, source_list = answer_query(user_query)
            print(f"\n✅ Answer:\n{answer}\n")
            print("Sources:")
            for src in source_list:
                print(f" - {src}")
        except Exception as e:
            logging.exception("❌ Error occurred while answering query")
            print("❌ An error occurred. See logs for details.")
