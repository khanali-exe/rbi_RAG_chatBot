import os
import chromadb
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from utils.llm_utils import generate_answer

load_dotenv()

client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_collection("rbi_embeddings")

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

def main():
    while True:
        query = input("\nAsk your question (or type 'exit' to quit): ")
        if query.strip().lower() in ["exit", "quit"]:
            break

        query_embedding = embedding_model.encode(query).tolist()
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=1,
            include=["documents", "distances"]
        )

        top_chunk = results["documents"][0][0]
        score = results["distances"][0][0]

        print(f"\n📄 Top Retrieved Chunk (Score: {score}):\n{top_chunk[:500]}...\n")

        answer = generate_answer(query, top_chunk)
        print("\n🤖 Answer:\n", answer)

if __name__ == "__main__":
    main()
