from flask import Flask, request, jsonify
import os
import numpy as np
import faiss
import pickle
import requests

from flask_cors import CORS
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

# ======================
# APP INIT (ONLY ONCE)
# ======================

app = Flask(__name__)
CORS(app)

# ======================
# CONFIG
# ======================

UPLOAD_FOLDER = "pdfs"
INDEX_FOLDER = "indexes"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(INDEX_FOLDER, exist_ok=True)

embedder = SentenceTransformer("all-MiniLM-L6-v2")

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL_NAME = "llama3.2:3b"

# ======================
# UPLOAD PDF
# ======================

@app.route("/upload", methods=["POST"])
def upload_pdf():

    print("\n===== UPLOAD REQUEST =====")

    company_name = request.form.get("company_name")
    pdf_file = request.files.get("pdf")

    print("Company:", company_name)
    print("File:", pdf_file.filename if pdf_file else None)

    if not company_name or not pdf_file:
        return jsonify({"error": "Missing data"}), 400

    pdf_path = os.path.join(UPLOAD_FOLDER, f"{company_name}.pdf")
    pdf_file.save(pdf_path)

    print("Saved PDF:", pdf_path)

    # Extract text
    reader = PdfReader(pdf_path)

    text = ""
    for i, page in enumerate(reader.pages):
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"

    print("Extracted text length:", len(text))

    # Chunking
    chunk_size = 500
    chunks = [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]

    print("Chunks:", len(chunks))

    # Embeddings
    embeddings = embedder.encode(chunks)
    embeddings = np.array(embeddings, dtype=np.float32)

    # FAISS index
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)

    index_path = os.path.join(INDEX_FOLDER, f"{company_name}.faiss")
    chunks_path = os.path.join(INDEX_FOLDER, f"{company_name}_chunks.pkl")

    faiss.write_index(index, index_path)

    with open(chunks_path, "wb") as f:
        pickle.dump(chunks, f)

    print("Index saved:", index_path)

    return jsonify({
        "message": "Upload successful",
        "company": company_name
    })


# ======================
# ASK QUESTION
# ======================

@app.route("/ask", methods=["POST"])
def ask_question():

    print("\n===== ASK REQUEST =====")

    data = request.get_json()

    company_name = data.get("company_name")
    question = data.get("question")

    print("Company:", company_name)
    print("Question:", question)

    index_path = os.path.join(INDEX_FOLDER, f"{company_name}.faiss")
    chunks_path = os.path.join(INDEX_FOLDER, f"{company_name}_chunks.pkl")

    if not os.path.exists(index_path):
        return jsonify({"error": "Index not found"}), 404

    index = faiss.read_index(index_path)

    with open(chunks_path, "rb") as f:
        chunks = pickle.load(f)

    print("Chunks loaded:", len(chunks))

    query_embedding = embedder.encode([question])
    query_embedding = np.array(query_embedding, dtype=np.float32)

    D, I = index.search(query_embedding, k=3)

    print("Top chunks:", I[0])

    context = "\n\n".join([chunks[i] for i in I[0]])
    print("Context for LLM:", context)
    
    conversation_history=""
    
    prompt = f"""
Answer ONLY using the context below.

Context:
{context}

Question:
{question}
Last 4 messages of the conversation:
{conversation_history}
if there is nothing in conversation consider it as new chat.
Rules:
1)this must stricly based on the context provided.
2)If the answer is not present in the context, appologize and give contact information if available ,nothing other than that. .
3)you are going to talk to a customer, so be polite and helpful.
4)be confident in your answer, and do not say "I am an AI language model" or anything like that.
5)never say like based on the information provided, just give the answer without any preface.
6)the answer should be concise and to the point, and not more than 4 sentences.
7)give a composed and short reply that engages the customer, and encourages them to ask more questions if they have any.
8)if not available in context, please dont say that it is not in the context
"""

    print("Sending to LLM...")

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False
        }
    )

    answer = response.json()["message"]["content"]

    print("Answer generated")

    return jsonify({
        "company": company_name,
        "question": question,
        "answer": answer
    })


# ======================
# RUN SERVER
# ======================

if __name__ == "__main__":
    app.run(debug=True)