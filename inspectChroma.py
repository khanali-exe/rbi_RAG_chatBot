import os
import chainlit as cl
import requests
import chromadb
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# Load .env variables
load_dotenv()

HF_API_KEY = os.getenv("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")

# Load embedding model
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

# Initialize ChromaDB client (local directory for persistence)
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection(name="rbi_embeddings")


# Function: Retrieve chunks using cosine similarity from ChromaDB
def retrieve_chunks(query):
    query_embedding = embedding_model.encode([query])[0]  # Single vector

    # Fetch all stored embeddings + texts from ChromaDB
    results = collection.get(include=["embeddings", "documents"])

    if not results or len(results["embeddings"]) == 0:
        print("❌ No embeddings found in ChromaDB.")
        return []

    all_embeddings = np.array(results["embeddings"])
    all_texts = results["documents"]

    # Calculate cosine similarity
    sims = cosine_similarity([query_embedding], all_embeddings)[0]
    top_indices = np.argsort(sims)[::-1][:3]  # Top 3 chunks

    top_chunks = [all_texts[i] for i in top_indices]
    print("\n🔍 Top Matching Chunks:\n", top_chunks)
    return top_chunks


# Function: Generate LLM Answer using Hugging Face Inference API
def generate_answer(question, context_chunks):
    context = "\n\n".join(context_chunks)

    prompt = f"""[INST] You are a helpful assistant. Use the context below to answer the question.

    Context: {context}

    Question: {question} [/INST]"""

    headers = {
        "Authorization": f"Bearer {HF_API_KEY}",
        "Content-Type": "application/json"
    }

    payload = {
        "inputs": prompt,
        "parameters": {
            "max_new_tokens": 300,
            "temperature": 0.7
        }
    }

    response = requests.post(
        "https://api-inference.huggingface.co/models/openchat/openchat-3.5-0106",
        headers=headers,
        json=payload
    )

    try:
        result = response.json()
        return result[0]["generated_text"].split("[/INST]")[-1].strip()
    except Exception as e:
        print(f"⚠️ Hugging Face API error: {response.text}")
        return f"⚠️ Error from OpenChat: {e}"


# Chainlit Handlers
@cl.on_chat_start
async def start():
    await cl.Message("👋 Hi! Ask me any question about the RBI document.").send()


@cl.on_message
async def handle_message(message):
    user_query = message.content
    print(f"🔹 User Query: {user_query}")

    chunks = retrieve_chunks(user_query)

    if not chunks:
        await cl.Message("❗ No relevant content found.").send()
        return

    answer = generate_answer(user_query, chunks)
    await cl.Message(answer).send()
