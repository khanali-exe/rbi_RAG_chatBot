import chromadb
import chainlit as cl
import google.generativeai as genai

# Configure Gemini API (put your key here)
GEMINI_API_KEY = "AIzaSyCLFxf68kK9DfIdYPcvFtqiISssJGb3ui8"
genai.configure(api_key=GEMINI_API_KEY)
gemini_model = genai.GenerativeModel("gemini-2.5-flash")

# ChromaDB
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_collection("rbi_embeddings")

# Number of chunks to use
TOP_K = 1

@cl.on_message
async def on_message(message: cl.Message):
    user_query = message.content.strip()
    await cl.Message(content=f"🔎 Fetching top {TOP_K} relevant chunk(s)...").send()

    results = collection.query(
        query_texts=[user_query],
        n_results=TOP_K,
        include=["documents", "distances"]
    )
    documents = results['documents'][0]
    scores = results['distances'][0]

    if not documents:
        await cl.Message(content="❗ No relevant context found. Please try another question.").send()
        return

    context = "\n\n".join([f"Chunk {i+1} (score: {scores[i]:.4f}):\n{doc}" for i, doc in enumerate(documents)])
    rag_prompt = (
        f"Use the following context to answer the question as thoroughly and comprehensively as possible. "
	f"Your answer should be detailed, clear, and elaborate on important points or examples. "
	f"Do NOT give a short or one-line response—explain using multiple full sentences and include any relevant details from the context."
        f"Context:\n{context}\n\n"
        f"Question: {user_query}\n"
        f"Answer:"
    )

    await cl.Message(content="💬 Generating answer, please wait...").send()
    try:
        response = gemini_model.generate_content(rag_prompt)
        await cl.Message(content=f"🤖 Answer:\n{response.text}").send()
    except Exception as e:
        await cl.Message(content=f"❗ Gemini API Error:\n{e}").send()
