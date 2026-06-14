# Web Research Assistant

A RAG-based web research assistant built with LangChain, Groq, Chroma, and Streamlit.

## What It Does
- Accepts up to 3 URLs as knowledge sources
- Builds a vector knowledge base from the web content
- Answers natural language questions grounded in those sources
- Shows which sources supported each answer

## Tech Stack
- Streamlit — UI
- LangChain — RAG pipeline
- Groq API — LLM (openai/gpt-oss-120b)
- Chroma — Vector database
- HuggingFace sentence-transformers — Embeddings

## Setup

### 1. Clone the repository
### 2. Create virtual environment
### 3. Install dependencies
### 4. Configure environment
Add your Groq API key inside `.env`
### 5. Run the app
## Project Structure
PRACTICE-PROJECT-1/
├── app.py              # Streamlit UI
├── rag.py              # RAG pipeline
├── prompt.py           # LLM prompt template
├── requirements.txt    # Dependencies
├── .env.example        # Environment variable template
└── data/
 └── info.txt           # Project notes

## Notes
- Build the knowledge base before asking questions
- Wikipedia URLs are supported via WikipediaLoader
- Vector store resets on each new URL submission
