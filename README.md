# EduMate AI 🎓

**An AI-Powered Educational Assistant for University Students**

EduMate AI is an intelligent educational assistant designed to help university students understand their academic course materials through an interactive conversational interface. It combines Google's Gemini models, LangChain, and a custom Retrieval-Augmented Generation (RAG) pipeline to generate context-aware answers grounded in uploaded course resources.

The system supports multiple academic courses, hybrid information retrieval, conversation-aware question processing, progressive response streaming, and full-lecture summarization.

## 🚀 Key Features

- **Conversational AI:** Ask questions about university subjects through an interactive chat interface.
- **Retrieval-Augmented Generation (RAG):** Retrieve relevant information from course materials before generating answers.
- **Context-Aware Conversations:** Maintain conversation history and rewrite follow-up questions to improve retrieval relevance.
- **Hybrid Retrieval:** Combine semantic similarity search and BM25 keyword-based ranking using Reciprocal Rank Fusion (RRF).
- **Multiple Courses:** Supports six academic courses:
  - Artificial Intelligence
  - Database Systems
  - Digital Control
  - Microprocessor Design and Architecture
  - Quality Control
  - Signals and Systems
- **Advanced PDF Processing:** Extract text from PDF documents using PyMuPDF and process scanned content using Tesseract OCR.
- **Selective Gemini Vision Analysis:** Analyze relevant pages containing diagrams and visual information to enrich the extracted course content.
- **Full-Lecture Summarization:** Generate lecture summaries using a Map-Reduce workflow over retrieved lecture chunks, with batch processing and recursive reduction when needed.
- **Streaming Responses:** Display AI-generated answers progressively through the chat interface.
- **LangChain Integration:** Use LangChain components for prompt construction, conversation history, question rewriting, model interaction, and response parsing.

## 📊 Project Statistics

The latest full ingestion process completed successfully with the following results:

| Metric | Result |
|---|---:|
| Academic Courses | 6 |
| PDF Files Processed | 56 |
| Failed or Skipped Files | 0 |
| Chunks Stored in ChromaDB | 21,187 |
| Vector Database | ChromaDB |
| Embedding Model | paraphrase-multilingual-MiniLM-L12-v2 |

*These figures represent the latest successful ingestion run and may change when new course materials are added.*

## 📚 Project Documentation

Explore the project documentation and presentation:

- **Technical Report:** [Read the EduMate AI Technical Report](docs/EduMate_AI_Technical_Report.docx)
- **Presentation (PDF):** [View Presentation](docs/presentation/EduMate%20AI%20academic%20project%20presentation.pdf)
- **Presentation (PowerPoint):** [Download PowerPoint](docs/presentation/EduMate%20AI%20academic%20project%20presentation.pptx)
- **Online Presentation:** [View on Canva](https://canva.link/2bhwhopzgu7sbyz)

## 🛠️ Technology Stack

| Component | Technologies |
|---|---|
| Programming Language | Python |
| Large Language Model | Google Gemini |
| LLM Orchestration | LangChain |
| Frontend | Streamlit |
| Backend API | FastAPI |
| Vector Database | ChromaDB |
| Embeddings | Sentence Transformers |
| Retrieval | Semantic Search, BM25, Reciprocal Rank Fusion |
| PDF Processing | PyMuPDF |
| OCR | Tesseract, pytesseract |
| Image Processing | Pillow |

## 🏗️ System Architecture

EduMate AI follows a modular architecture that separates the user interface, API layer, language-model orchestration, and retrieval pipeline.

1. **Frontend:** Streamlit provides the interactive chat interface and displays progressively generated responses.
2. **Backend:** FastAPI receives user requests, validates them, and coordinates chat operations.
3. **Question Processing:** LangChain manages prompt construction, conversation history, follow-up question rewriting, model invocation, and response parsing.
4. **Retrieval Pipeline:** The custom RAG pipeline searches the ChromaDB vector store and combines semantic and keyword-based results using Reciprocal Rank Fusion.
5. **Context Assembly:** Relevant retrieved chunks are organized and passed to the language model as supporting context.
6. **Answer Generation:** Google Gemini generates responses grounded in the retrieved course content.
7. **Lecture Summarization:** A Map-Reduce workflow processes lecture chunks in batches and combines intermediate summaries into a final lecture summary.

### PDF Ingestion Workflow

The ingestion pipeline prepares course materials for retrieval:

1. Discover PDF files in the course directories.
2. Extract text and page information using PyMuPDF.
3. Apply OCR using Tesseract when processing scanned content.
4. Perform selective Gemini Vision analysis on relevant pages containing useful visual information.
5. Split extracted content into page-aware chunks and attach metadata.
6. Generate embeddings using Sentence Transformers.
7. Store the resulting chunks and metadata in ChromaDB.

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
│       ├── EduMate AI academic project presentation.pdf
│       └── EduMate AI academic project presentation.pptx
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

Create a `.env` file in the project root using `.env.example` as a template. Add your Google Gemini API key using the variable name specified in the template.

**Never commit your `.env` file or expose your API key.**

### 5. Prepare Course Materials

Place your authorized course PDF materials in the appropriate course directories under `data/`.

The course PDFs and generated ChromaDB database are not included in this repository. You must provide the course materials and run the project's ingestion process to build your local vector store.

Run the full ingestion process:

```bash
python ingest.py
```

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

## 🧪 Testing and Validation

The project tests and supporting checks are organized into four categories:

- `unit/`: Unit tests for individual components.
- `integration/`: Integration tests for application workflows.
- `diagnostics/`: Diagnostic checks for data processing and retrieval components.
- `manual/`: Manual tests for external services and LLM workflows.

Python compilation and Git whitespace checks have also been used during development.

## 🔐 Security and Data

- API keys and sensitive configuration must be stored in environment variables.
- Course materials are not included in the public repository.
- ChromaDB files are generated locally and excluded from Git tracking.
- The `.env` file and other secret configuration files must not be committed.
- Only course materials that the user is authorized to process should be used.

## ⚠️ Limitations and Future Work

- Answer quality depends on the quality, completeness, and clarity of the uploaded course materials.
- OCR and visual analysis may not perfectly interpret every scanned page, diagram, or image.
- Responses depend on the availability and usage limits of the configured Gemini model.
- The current system does not include a comprehensive benchmark of retrieval accuracy or response latency.
- Future improvements may include more systematic evaluation, retrieval optimization, expanded document support, and workflow orchestration using frameworks such as LangGraph.

## 🎯 Project Goal

EduMate AI aims to make university learning more interactive and accessible by combining Large Language Models with Retrieval-Augmented Generation. By grounding responses in academic course materials, the system helps students explore lectures, ask contextual questions, and generate structured lecture summaries through natural language interaction.

---

**Developed by [Abdelrahman Khfaga](https://github.com/abdelrahmankhfagaa-commits)**

Academic Project — Generative AI and LLM Applications.