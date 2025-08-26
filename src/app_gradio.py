import os
from dotenv import load_dotenv
import gradio as gr
import numpy as np
from sklearn.manifold import TSNE
import plotly.graph_objects as go
import doc as doc
import vector_store as vector_store

# Load environment variables
load_dotenv(override=True)
os.environ['OPENAI_API_KEY'] = os.getenv('OPENAI_API_KEY', 'your-key-if-not-using-env')
MODEL = "gpt-4o-mini"
db_name = "vector_db"

def initialize_data():
    documents = doc.load_documents()
    chunks = doc.split_and_report_documents(documents)
    len(chunks)
    collection = vector_store.create_vectorstore(chunks, db_name)
    
    result = collection.get(include=['embeddings', 'documents', 'metadatas'])
    vectors = np.array(result['embeddings'])
    documents = result['documents']
    doc_types = [metadata['doc_type'] for metadata in result['metadatas']]
    colors = [['blue', 'green', 'red', 'orange'][['products', 'employees', 'contracts', 'company'].index(t)] for t in doc_types]

    return vectors, documents, doc_types, colors

def create_2d_plot():
    """Create 2D visualization of document vectors"""
    vectors, documents, doc_types, colors = initialize_data()
    
    vectors_array = np.array(vectors, dtype=np.float32)
    if vectors_array.ndim == 1:
        vectors_array = vectors_array.reshape(1, -1)
    
    # Configure t-SNE for better convergence
    tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(vectors_array) - 1),
                init='random', learning_rate=200)
    reduced_vectors = tsne.fit_transform(vectors_array)
    
    fig = go.Figure(data=[go.Scatter(
        x=reduced_vectors[:, 0],
        y=reduced_vectors[:, 1],
        mode='markers',
        marker=dict(size=5, color=colors, opacity=0.8),
        text=[f"Type: {t}<br>Text: {d[:100]}..." for t, d in zip(doc_types, documents)],
        hoverinfo='text'
    )])

    fig.update_layout(
        title='2D Vector Store Visualization',
        xaxis_title='t-SNE Component 1',
        yaxis_title='t-SNE Component 2',
        width=800,
        height=600,
        margin=dict(r=20, b=10, l=10, t=40)
    )
    
    return fig

def create_3d_plot():
    """Create 3D visualization of document vectors"""
    vectors, documents, doc_types, colors = initialize_data()
    
    # Convert vectors to float32 and ensure they are 2D
    vectors_array = np.array(vectors, dtype=np.float32)
    if vectors_array.ndim == 1:
        vectors_array = vectors_array.reshape(1, -1)
    
    # Configure t-SNE for better convergence
    tsne = TSNE(n_components=3, random_state=42, perplexity=min(30, len(vectors_array) - 1),
                init='random', learning_rate=200)
    reduced_vectors = tsne.fit_transform(vectors_array)
    
    fig = go.Figure(data=[go.Scatter3d(
        x=reduced_vectors[:, 0],
        y=reduced_vectors[:, 1],
        z=reduced_vectors[:, 2],
        mode='markers',
        marker=dict(size=5, color=colors, opacity=0.8),
        text=[f"Type: {t}<br>Text: {d[:100]}..." for t, d in zip(doc_types, documents)],
        hoverinfo='text'
    )])

    fig.update_layout(
        title='3D Vector Store Visualization',
        scene=dict(
            xaxis_title='t-SNE Component 1',
            yaxis_title='t-SNE Component 2',
            zaxis_title='t-SNE Component 3'
        ),
        width=900,
        height=700,
        margin=dict(r=20, b=10, l=10, t=40)
    )
    
    return fig

# Create Gradio interface
with gr.Blocks() as demo:
    gr.Markdown("# Document Vector Store Visualization")
    gr.Markdown("Click the buttons below to generate 2D and 3D visualizations of document vectors.")
    
    with gr.Row():
        btn_2d = gr.Button("Generate 2D Visualization")
        btn_3d = gr.Button("Generate 3D Visualization")
    
    with gr.Row():
        plot_2d = gr.Plot(label="2D Visualization")
        plot_3d = gr.Plot(label="3D Visualization")
    
    # Connect buttons to their respective functions
    btn_2d.click(fn=create_2d_plot, outputs=plot_2d)
    btn_3d.click(fn=create_3d_plot, outputs=plot_3d)

if __name__ == "__main__":
    demo.launch()