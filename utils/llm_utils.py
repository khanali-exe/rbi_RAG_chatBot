import os
import requests
from dotenv import load_dotenv

load_dotenv()

HF_API_KEY = os.getenv("HF_API_KEY")
HF_MODEL_NAME = os.getenv("HF_MODEL_NAME")
HF_API_URL = f"https://api-inference.huggingface.co/models/{HF_MODEL_NAME}"

def generate_answer(question, context):
    prompt = f"""[INST] Answer the following question using the given context.

Context:
{context}

Question:
{question} [/INST]"""

    headers = {
        "Authorization": f"Bearer {HF_API_KEY}",
        "Content-Type": "application/json"
    }

    payload = {
        "inputs": prompt,
        "parameters": {
            "max_new_tokens": 500,
            "temperature": 0.7,
            "return_full_text": False
        }
    }

    response = requests.post(HF_API_URL, headers=headers, json=payload)
    print("Status Code:", response.status_code)  # Debugging line
    print("Response Text:", response.text[:500])  # Avoid long outputs

    try:
        result = response.json()
        if isinstance(result, list) and "generated_text" in result[0]:
            return result[0]["generated_text"]
        elif isinstance(result, dict) and "error" in result:
            return f"❗ Error from OpenChat: {result['error']}"
        else:
            return f"❗ Unexpected response format: {result}"
    except Exception as e:
        return f"❗ Error parsing response: {e}"
