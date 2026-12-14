# Document Q&A Chatbot

A PDF-based question-answering application built with **Retrieval-Augmented Generation (RAG)**. Upload a document, ask questions about its content, and receive AI-generated answers using semantic search, Cohere reranking, and an LLM.

The application combines LangChain, Hugging Face embeddings, an in-memory vector store, and Streamlit to create a conversational interface for interacting with PDF documents.

## Features

- **PDF Processing:** Extract text from uploaded PDF documents using PyMuPDF.
- **Text Chunking:** Split extracted content into smaller, overlapping chunks.
- **Embedding Generation:** Generate text embeddings using Hugging Face's Sentence Transformers.
- **Vector Storage:** Store document embeddings using LangChain's InMemoryVectorStore.
- **Semantic Retrieval:** Retrieve the 10 most relevant document chunks for a user query.
- **Document Reranking:** Use Cohere Rerank to select the 3 most relevant chunks.
- **LLM Integration:** Generate responses using Groq-hosted `openai/gpt-oss-20b`.
- **Interactive Chat:** Ask questions through a Streamlit chat interface.
- **Session-Based History:** Maintain conversation messages using Streamlit session state.

## How It Works

The application follows a Retrieval-Augmented Generation pipeline.

### 1. Document Ingestion

1. The user uploads a PDF document.
2. PyMuPDF extracts the document text.
3. RecursiveCharacterTextSplitter divides the text into chunks.
4. Hugging Face's `all-MiniLM-L6-v2` model converts the chunks into vector embeddings.
5. The embeddings and corresponding documents are stored in an InMemoryVectorStore.

### 2. Question Answering

1. The user submits a question through the chat interface.
2. Semantic similarity search retrieves the 10 most relevant document chunks.
3. Cohere Rerank evaluates the retrieved chunks against the question.
4. The 3 highest-ranked chunks are selected.
5. The selected content is combined into a context prompt.
6. The Groq-hosted LLM generates an answer using the supplied context.
7. The response is displayed in the Streamlit chat interface.

## Architecture

```text
          PDF DOCUMENT
                |
                v
          PyMuPDF Loader
                |
                v
          Text Extraction
                |
                v
          Text Chunking
                |
                v
       Hugging Face Embeddings
                |
                v
         InMemoryVectorStore
                |
                |
          USER QUESTION
                |
                v
         Similarity Search
             Top 10
                |
                v
          Cohere Rerank
              Top 3
                |
                v
        Context Construction
                |
                v
           Groq LLM
                |
                v
         Generated Answer
```

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Application development |
| LangChain | RAG pipeline and integrations |
| Streamlit | Web interface |
| PyMuPDF | PDF text extraction |
| Hugging Face | Text embedding generation |
| all-MiniLM-L6-v2 | Embedding model |
| InMemoryVectorStore | Vector storage and retrieval |
| Cohere Rerank | Document reranking |
| Groq | LLM inference |
| python-dotenv | Environment variable management |

## Project Structure

```text
Document-QA-Chatbot/
│
├── app.py              # Main application and RAG pipeline
├── reranker.py         # Cohere reranking functionality
├── requirements.txt    # Python dependencies
├── .gitignore          # Git exclusion rules
├── README.md           # Project documentation
│
└── uploads/            # Local PDF upload directory
```

## Getting Started

### Prerequisites

- Python 3.10 or newer
- Groq API key
- Cohere API key

### 1. Clone the Repository

```bash
git clone https://github.com/syed-md-moin/Document-QA-Chatbot.git

cd Document-QA-Chatbot
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

**Windows**

```bash
venv\Scripts\activate
```

**Linux / macOS**

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
COHERE_API_KEY=your_cohere_api_key
```

API keys can be obtained from:

- [Groq Console](https://console.groq.com/)
- [Cohere Dashboard](https://dashboard.cohere.com/)

Keep your `.env` file private. Never commit API keys or credentials to GitHub.

### 5. Create the Upload Directory

```bash
mkdir uploads
```

### 6. Run the Application

```bash
streamlit run app.py
```

Open the local URL provided by Streamlit in your browser.

## Configuration

The current implementation uses the following settings:

| Component | Configuration |
|---|---|
| Embedding Model | `sentence-transformers/all-MiniLM-L6-v2` |
| Chunk Size | 300 characters |
| Chunk Overlap | 50 characters |
| Initial Retrieval | 10 chunks |
| Reranking Model | `rerank-english-v3.0` |
| Reranked Results | 3 chunks |
| Chat Model | `openai/gpt-oss-20b` via Groq |
| Vector Store | InMemoryVectorStore |

## Current Limitations

- PDF documents only.
- One uploaded document per application session.
- Vector embeddings are stored in memory and are not persisted across application restarts.
- Uploaded PDF files are stored locally.
- An active Cohere API connection is required for reranking.
- Answers are generated using retrieved document context, but strict source grounding is not guaranteed.

## Future Improvements

- Multiple PDF document support.
- Persistent vector database integration.
- Source citations with PDF page numbers.
- Improved conversational context handling.
- Streaming LLM responses.
- Better handling of unsupported questions and hallucinations.
- Improved document upload and processing error handling.

## Author

**Syed Mohammed Moinuddin**

GitHub: [@syed-md-moin](https://github.com/syed-md-moin)

---

Built to explore Retrieval-Augmented Generation, semantic search, document reranking, and LLM-powered applications.
