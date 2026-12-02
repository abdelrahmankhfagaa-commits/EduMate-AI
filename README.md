# EduMate AI 🎓

**An AI-Powered Educational Assistant for University Students**

EduMate AI is an intelligent educational assistant designed to help university students understand their course materials through an interactive conversational interface. It uses Google's Gemini models, LangChain, and Retrieval-Augmented Generation (RAG) to provide context-aware answers grounded in uploaded course resources.

## 🚀 Key Features

- **Conversational AI:** Ask questions about university subjects using a chat-based interface.
- **Retrieval-Augmented Generation (RAG):** Retrieve relevant information from course materials before generating answers.
- **Context-Aware Conversations:** Maintain conversation history and rewrite follow-up questions to improve retrieval.
- **Hybrid Retrieval:** Combine semantic similarity and BM25-based ranking with Reciprocal Rank Fusion (RRF).
- **Multiple Courses:** Supports six academic courses:
  - Artificial Intelligence
  - Database Systems
  - Digital Control
  - Microprocessor Design and Architecture
  - Quality Control
  - Signals and Systems
- **PDF Processing:** Extract and process text from PDF documents, including scanned PDFs using OCR.
- **Streaming Responses:** Display AI-generated answers progressively through the chat interface.

## 📚 Project Documentation

Explore the project documentation and presentation:

- **Technical Report:** [Read the EduMate AI Technical Report](docs/EduMate_AI_Technical_Report.docx)
- **Presentation (PDF):** [View Presentation](docs/presentation/EduMate_AI_Presentation.pdf)
- **Presentation (PowerPoint):** [Download PowerPoint](docs/presentation/EduMate_AI_Presentation.pptx)
- **Online Presentation:** [View on Canva](https://canva.link/2bhwhopzgu7sbyz)

## 🛠️ Technology Stack

| **Component**        | **Technologies**           |
| -------------------- | -------------------------- |
| Programming Language | Python                     |
| LLM                  | Google Gemini              |
| LLM Orchestration    | LangChain                  |
| Frontend             | Streamlit                  |
| Backend API          | FastAPI                    |
| Vector Database      | ChromaDB                   |
| Embeddings           | Sentence Transformers      |
| Retrieval            | Semantic Search, BM25, RRF |
| PDF Processing       | PyMuPDF, pypdf             |
| OCR                  | Tesseract, pytesseract     |

## 🏗️ System Architecture

EduMate AI follows a modular architecture:

1. **Frontend:** Streamlit provides the interactive chat interface.
2. **Backend:** FastAPI receives user questions and manages chat requests.
3. **Question Processing:** LangChain handles prompt construction, conversation history, question rewriting, model invocation, and response streaming.
4. **Retrieval Pipeline:** The custom RAG pipeline searches the ChromaDB vector store and ranks relevant chunks using hybrid retrieval.
5. **Generation:** Gemini generates answers using the retrieved context.

## 📁 Project Structure

```text
EduMate-AI/
│
├── ai/
│   └── llm.py
│
├── backend/
│   ├── main.py
│   ├── chat_service.py
│   └── schemas.py
│
├── frontend/
│   └── app.py
│
├── rag/
│   ├── chunking.py
│   ├── embeddings.py
│   ├── pdf_loader.py
│   └── vector_store.py
│
├── tests/
│   ├── diagnostics/
│   ├── integration/
│   ├── manual/
│   └── unit/
│
├── data/
├── docs/
│   ├── EduMate_AI_Technical_Report.docx
│   └── presentation/
│       ├── EduMate_AI_Presentation.pdf
│       └── EduMate_AI_Presentation.pptx
│
├── ingest.py
├── requirements.txt
├── .env.example
└── .gitignore
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/abdelrahmankhfagaa-commits/EduMate-AI.git
cd EduMate-AI
```

### 2. Create and Activate a Virtual Environment

On Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root using `.env.example` as a template, then add your Google Gemini API key using the variable name specified in the template.

**Never commit your `.env` file or expose your API key.**

### 5. Prepare Course Materials

Place your authorized course PDF materials in the appropriate course folders under `data/`.

The course PDFs and generated ChromaDB database are not included in this repository. You need to provide the materials and run the ingestion process to build your local vector store.

### 6. Run the Application

Start the FastAPI backend in the first terminal:

```bash
uvicorn backend.main:app --reload
```

Start the Streamlit frontend in a second terminal:

```bash
streamlit run frontend/app.py
```

Open the frontend at:

```text
http://localhost:8501
```

FastAPI documentation is available at:

```text
http://127.0.0.1:8000/docs
```

## 🧪 Testing

The project tests are organized into four categories:

- `unit/`: Unit tests for individual components.
- `integration/`: Integration tests for application workflows.
- `diagnostics/`: Diagnostic tests for data processing and retrieval components.
- `manual/`: Manual tests for external services and LLM workflows.

## 🔐 Security and Data

- API keys and secrets must be stored in environment variables.
- Course materials are not included in the public repository.
- ChromaDB files are generated locally and excluded from Git tracking.

## 🎯 Project Goal

EduMate AI aims to make university learning more interactive and accessible by combining Large Language Models with Retrieval-Augmented Generation, helping students explore their academic materials through natural language questions.

---

**Developed by [Abdelrahman Khfaga](https://github.com/abdelrahmankhfagaa-commits)**

Academic Project — Generative AI and LLM Applications.