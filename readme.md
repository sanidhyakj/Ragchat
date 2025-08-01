# PDF Assistant System

A comprehensive AI-powered document analysis system that enables intelligent question-answering over PDF collections using semantic search, vector embeddings, and large language models.

## Overview

The PDF Assistant System transforms static PDF documents into an interactive, searchable knowledge base. Users can ask natural language questions and receive accurate answers with source attribution, making it ideal for research, document analysis, and knowledge management.

## System Architecture

The system consists of four main components:

### 1. PDF Indexing Pipeline (`loading.py`)
- **Purpose**: Processes PDF files to create a searchable vector database
- **Key Features**:
  - Automatic text extraction from PDFs using PyMuPDF
  - Intelligent text chunking with RecursiveCharacterTextSplitter
  - Vector embedding generation via external API with retry logic
  - FAISS vector index storage for fast similarity search
  - Processed file tracking to avoid duplicate processing

### 2. Query Processing Engine (`fetch.py`)
- **Purpose**: Handles question-answering using semantic search and LLM integration
- **Key Features**:
  - Semantic vector search through FAISS index
  - Transformer-based reranking for improved relevance
  - Intelligent token management and summarization
  - Multiple summarization strategies (Map-Reduce, Refine, Hierarchical)
  - Remote LLM integration with custom API wrapper
  - Source attribution and context management

### 3. Web Interface (`app.py`)
- **Purpose**: Streamlit-based frontend for user interaction
- **Key Features**:
  - Interactive chat interface
  - Real-time question-answering
  - Source document visualization
  - Session management and chat history
  - Configurable display options
  - Error handling and user feedback

### 4. Database Management (`clear.py`)
- **Purpose**: Utility for resetting the vector database
- **Key Features**:
  - Safe database reset with verification
  - FAISS index cleanup
  - Processed files list reset
  - Prevention of accidental data loss


### Setup
1. Clone the repository
2. Install dependencies
3. Configure API settings in `config_load.json` and `config_fetch.json`
4. Place PDF documents in the designated input directory

## Configuration

### config_load.json
Configure the PDF indexing pipeline:
- Embedding API endpoint and credentials
- Text chunking parameters
- Input/output directories
- Logging settings

### config_fetch.json
Configure the query processing engine:
- LLM API endpoint and credentials
- Retrieval parameters
- Summarization settings
- Reranking model configuration

## Usage

### 1. Clear Database (Before Indexing)
```bash
python clear.py
```
**Important**: Always clear the database before running the indexing pipeline to ensure clean data and avoid conflicts with previously processed documents.

### 2. Index PDF Documents
```bash
python loading.py
```
This processes all PDF files and creates the vector index.

### 3. Start the Web Interface
```bash
streamlit run app.py
```
Access the interactive chat interface at `http://localhost:8501`

### 4. Command Line Interface
```bash
python fetch.py
```
Use the CLI for direct question-answering without the web interface.

### 5. Reset Database (for maintenance)
```bash
python clear.py
```
Follow the verification prompt to reset the vector database.

## Workflow

### Phase 0: Database Preparation
1. **Clean Slate**: Clear existing vector database and processed files list
2. **Verification**: Confirm database reset before proceeding

### Phase 1: PDF Indexing
1. **Input Processing**: Load PDF documents and configuration
2. **Text Extraction**: Extract text content using PyMuPDF
3. **Document Conversion**: Convert to LangChain Document format
4. **Text Chunking**: Split text using RecursiveCharacterTextSplitter
5. **Embedding Generation**: Create vector embeddings via external API
6. **Index Storage**: Store embeddings in FAISS vector database
7. **Tracking**: Update processed files list

### Phase 2: Query Processing
1. **User Input**: Receive question through web interface or CLI
2. **Vector Search**: Perform semantic search in FAISS index
3. **Reranking**: Apply transformer-based reranking for relevance
4. **Token Management**: Assess content length and summarization needs
5. **Summarization**: Apply appropriate summarization strategy if needed
6. **Answer Generation**: Generate response using remote LLM
7. **Source Attribution**: Include relevant document sources
8. **Display**: Present answer with sources in user interface

### Phase 3: Maintenance
- **Database Reset**: Clean vector index and processed files list
- **Monitoring**: Track system performance through logging
- **Configuration Updates**: Modify settings as needed

## Key Technologies

- **Vector Search**: FAISS for efficient similarity search
- **Text Processing**: LangChain for document handling and chunking
- **Embeddings**: HuggingFace Transformers and external APIs
- **PDF Processing**: PyMuPDF for text extraction
- **Web Interface**: Streamlit for interactive frontend
- **Language Models**: Remote LLM API integration
- **Reranking**: Transformer-based relevance scoring


## Technical Details

### Embedding Strategy
- External API integration with retry logic
- Chunk-level embeddings for precise retrieval
- Vector similarity search using FAISS

### Summarization Modes
- **Map-Reduce**: Summarize individual chunks, then combine
- **Refine**: Incrementally update summary with new information
- **Hierarchical**: Multi-stage summarization for large contexts

## Best Practices

### Database Management
- **Always clear the database before indexing**: Run `clear.py` before `loading.py` to ensure clean data
- **Verify configuration**: Check both config files before processing
- **Monitor logs**: Review log files for any processing errors or warnings
- **Backup important data**: Save configuration files and processed document lists

1. Clear database: `python clear.py`
2. Process PDFs: `python loading.py`
3. Start interface: `streamlit run app.py`
4. Begin querying your documents


Follow these steps in order to get the system up and running:

Step 1: Clear the Existing Database (Required)

Run the following command:

python clear.py

When prompted, type "lol" to confirm and proceed with clearing the index.

Step 2: Index Your PDFs

Start the indexing process by running:

python loading.py

➡️ Wait until all PDFs are fully processed.
Step 3: Launch the Interface

To open the web interface, run:

streamlit run app.py

💡 Optional:
If you prefer using the terminal interface instead, run:

python fetch.py
