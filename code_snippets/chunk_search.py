import os
import json
import numpy
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY")
)

folder = os.getenv("KB_DIR")
cache_file = os.getenv("KB_CACHE_FILE")

def walk_dir():
    docs_list = sorted(os.listdir(folder))
    documents = []
    
    for filename in docs_list:
        
        if not filename.endswith(".txt"):
            continue
        
        path = os.path.join(folder, filename)
        with open(path, "r", encoding = "utf-8") as f:
            documents.append({
                "source": filename,
                "text": f.read()
            })
    
    return documents

def load_chunks():
    try:
        with open(cache_file, "r", encoding="utf-8") as f:
            chunks_str = f.read()
            if chunks_str:
                chunks = json.loads(chunks_str)
                print(f"Cache already exist, loaded {len(chunks)} chunks...")
                return chunks
    except FileNotFoundError as e:
        pass

def save_chunks(chunks):
    print(f"Saving {len(chunks)} chunks as Cache...")
    with open(cache_file, "w") as f:
        json.dump(chunks, f, indent=2)

def chunk_document(document):
    chunks = []
    chunk_id = 0
    
    for chunk_text in document["text"].split("\n\n"):
        chunks.append({
            "source": document["source"],
            "chunk_id": chunk_id,
            "text": chunk_text.strip()
        })
        chunk_id += 1
        
    return chunks

def create_chunks():    
    chunks = []
    documents = walk_dir()
    
    for doc in documents:
        chunks.extend(chunk_document(doc))
    
    return chunks
    
def get_embedding(text):
    response = client.embeddings.create(
        model=os.getenv("EMBED_MODEL"),
        input=text
    )
    return response.data[0].embedding
    
def append_embeddings(chunks):
    for chunk in chunks:
        chunk["vector"] = get_embedding(chunk["text"])  
    
    return chunks

def cosine_similarity(A, B):
    dotProduct = numpy.dot(A, B)
    magnitude_a = numpy.linalg.norm(A)
    magnitude_b = numpy.linalg.norm(B)
    
    return dotProduct / (magnitude_a * magnitude_b)

def top_k_results(chunks, text, k = 3): 
    text_vector = get_embedding(text)
    results = []
    for chunk in chunks:
        score = cosine_similarity(chunk["vector"], text_vector) 
        results.append({
            "score": score,
            "source": chunk["source"],
            "text": chunk["text"],
            "size": len(chunk["text"])
        })
    
    results.sort(reverse=True, key = lambda result: result["score"])
    
    return results[:k]

def main():
    chunks = load_chunks()
    # create chunks for each document
    # append vector embeddings for each chunk
    if not chunks:
        chunks = create_chunks()
        chunks = append_embeddings(chunks)
        save_chunks(chunks)    

    text = input("You: ").strip()
    
    for r in top_k_results(chunks, text, 3):
        print(f" {r["score"]:.2f} - {r["source"]} - {r["size"]} characters")
        print(f"{r['text']}\n")
        
if __name__ == "__main__":
    main()

"""
You: what are the conditions of using the office laptop ?

 0.70 - acceptable_use_and_ai_policy.txt - 519 characters
1. ACCEPTABLE USE OF COMPANY SYSTEMS
- Company laptops, email, Slack, and cloud accounts are provided primarily for business purposes. Limited, incidental personal use is permitted provided it does not interfere with work, consume excessive bandwidth, or violate company policies.
- Installing unapproved software, browser extensions from untrusted publishers, or pirated media on company devices is prohibited.
- Employees have no expectation of privacy regarding data stored on or transmitted through company systems.

 0.64 - information_security_policy.txt - 428 characters
3. DEVICE AND NETWORK SECURITY
- All laptops must use full-disk encryption (FileVault on macOS, BitLocker on Windows) and auto-lock after 5 minutes of inactivity.
- Operating system security patches must be applied within 7 days of release.
- When working on public or untrusted Wi-Fi (airports, cafes, hotels), employees must connect through the corporate VPN.
- USB storage drives from unknown sources are strictly prohibited.

 0.59 - remote_and_hybrid_work_policy.txt - 429 characters
3. HOME OFFICE STIPEND AND EQUIPMENT
- New hires receive a company-managed laptop, charger, and a one-time $800 USD home office setup stipend for an ergonomic chair, desk, monitor, or peripherals.
- Existing employees receive an annual $300 USD workspace refresh stipend and $50 USD/month internet reimbursement via payroll.
- All company-issued hardware remains Acme Tech Solutions property and must be returned upon separation.
"""
