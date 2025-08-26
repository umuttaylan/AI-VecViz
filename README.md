# AI Vector Store Visualization Demo

This project demonstrates the visualization of document vectors using t-SNE and interactive plots. It's based on the RAG (Retrieval-Augmented Generation) and Vector Store concepts from [Ed Donner's LLM Engineering Course on Udemy](https://www.udemy.com/share/10bOXH3@pDmxX2e8T6TFLXb0HWAvkBtyS4sKWFLQn4sEDWgY7k9asDOKiJmfksXdCxYqvN9R/).

## Overview

This application:
- Loads documents from a knowledge base
- Creates vector embeddings using OpenAI's API
- Stores them in a Chroma vector store
- Provides interactive 2D and 3D visualizations of document relationships
- Uses Gradio for the web interface

## Features

- Document Processing:
  - Automatic document loading from knowledge base
  - Smart text chunking for better embedding
  - Document type categorization

- Vector Store:
  - OpenAI embeddings integration
  - Chroma vector store for efficient storage
  - Persistent storage of embeddings

- Visualization:
  - Interactive 2D visualization using t-SNE
  - Interactive 3D visualization using t-SNE
  - Color-coded document types
  - Hover information for documents

## Prerequisites

- Python 3.8 or higher
- OpenAI API key
- Required Python packages (see requirements.txt)

## Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/AI-VectorDemo.git
cd AI-VectorDemo
```

2. Create and activate a virtual environment:
```bash
python -m venv .venv
# On Windows:
.venv\Scripts\activate
# On Linux/Mac:
source .venv/bin/activate
```

3. Install the required packages:
```bash
pip install -r requirements.txt
```

4. Create a `.env` file in the root directory and add your OpenAI API key:
```env
OPENAI_API_KEY=your-api-key-here
EMBEDDINGS_BACKEND=openai
VECTORSTORE_DIR=./vectorstore
COLLECTION_NAME=docs-v1
MODEL=gpt-4o-mini
db_name=vector_db
CHUNK_SIZE=800
CHUNK_OVERLAP=120
```

## Project Structure

```
AI-VectorDemo/
├── configs/
│   └── base.yaml         # Configuration settings
├── data/
│   ├── processed/        # Processed data
│   └── raw/             # Raw data
├── knowledge-base/       # Document storage
├── src/
│   ├── app_gradio.py    # Main Gradio application
│   ├── doc.py           # Document processing
│   ├── io.py            # Input/Output operations
│   └── vector_store.py  # Vector store operations
├── .env                 # Environment variables
└── requirements.txt     # Project dependencies
```

## Usage

1. Make sure your OpenAI API key is set in the `.env` file

2. Add your documents to the `knowledge-base` directory in appropriate subdirectories:
   - company/
   - contracts/
   - employees/
   - products/

3. Run the application:
```bash
python src/app_gradio.py
```

4. Open your web browser and navigate to the URL shown in the terminal (typically http://localhost:7860)

5. Use the interface:
   - Click "Generate 2D Visualization" to see the 2D plot
   - Click "Generate 3D Visualization" to see the 3D plot
   - Hover over points to see document details
   - Use mouse to zoom, pan, and rotate (3D only)

## Educational Note

This project is created for educational purposes as part of learning LLM Engineering concepts. It's based on the Vector Store and RAG concepts taught in [Ed Donner's LLM Engineering Course](https://www.udemy.com/share/10bOXH3@pDmxX2e8T6TFLXb0HWAvkBtyS4sKWFLQn4sEDWgY7k9asDOKiJmfksXdCxYqvN9R/). The original concepts and techniques have been adapted and enhanced with interactive visualizations for better understanding of vector embeddings and document relationships.

## License

This project is for educational purposes only. Please respect the original course content and licensing terms.
