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

    # create chunks for each document
    # append vector embeddings for each chunk
    chunks = create_chunks()
    chunks = append_embeddings(chunks)
    save_chunks(chunks)
    return chunks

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

chunks = load_chunks()

def search(text, k = 3): 
    text_vector = get_embedding(text)
    results = []
    for chunk in chunks:
        score = cosine_similarity(chunk["vector"], text_vector) 
        results.append({
            "score": score,
            "source": chunk["source"],
            "text": chunk["text"],
            "size": len(chunk["text"]),
            "chunk_id": chunk["chunk_id"]
        })
    
    results.sort(reverse=True, key = lambda result: result["score"])
    
    return results[:k]