import os
import fitz
from dotenv import load_dotenv
from langchain.text_splitter import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import chromadb

# Load environment
load_dotenv()

# Extract text from PDF
def extract_text_from_pdf(path):
    doc = fitz.open(path)
    return "\n".join([page.get_text() for page in doc])

# Split text into chunks
def chunk_text(text):
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.create_documents([text])
    return [chunk.page_content for chunk in chunks if chunk.page_content.strip()]

# Generate embeddings
def generate_embeddings(chunks):
    model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = model.encode(chunks, convert_to_numpy=True, show_progress_bar=True)
    return embeddings

# Store in ChromaDB
def store_in_chroma(chunks, embeddings):
    client = chromadb.PersistentClient(path="./chroma_db")
    
    # Freshly recreate collection every time
    try:
        client.delete_collection("rbi_embeddings")
    except:
        pass  # Skip if collection doesn't exist

    collection = client.create_collection("rbi_embeddings")

    ids = [f"chunk-{i}" for i in range(len(chunks))]
    collection.add(
        ids=ids,
        documents=chunks,
        embeddings=embeddings.tolist(),
    )

    print(f"✅ Uploaded {len(chunks)} chunks to ChromaDB!")

# Run pipeline
if __name__ == "__main__":
    pdf_path = "./data/AnnualReport.pdf"
    print("📄 Extracting text from PDF...")
    text = extract_text_from_pdf(pdf_path)

    print("✂️ Splitting into chunks...")
    chunks = chunk_text(text)
    print(f"💬 Total chunks: {len(chunks)}")

    print("🧠 Generating embeddings...")
    embeddings = generate_embeddings(chunks)

    print("💾 Storing in ChromaDB...")
    store_in_chroma(chunks, embeddings)
