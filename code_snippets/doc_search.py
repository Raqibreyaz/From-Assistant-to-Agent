import os
import numpy
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY")
)

folder = os.getenv("KB_DIR")

def walk_dir():
    docs_list = sorted(os.listdir(folder))
    documents = []
    
    for filename in docs_list:
        path = os.path.join(folder, filename)
        with open(path, "r", encoding = "utf-8") as f:
            documents.append({
                "source": filename,
                "text": f.read()
            })
    
    return documents

def get_embedding(text):
    response = client.embeddings.create(
        model=os.getenv("EMBED_MODEL"),
        input=text
    )
    return response.data[0].embedding
    
def append_embeddings(documents):
    for doc in documents:
        doc["vector"] = get_embedding(doc["text"])  
    
    return documents

def cosine_similarity(A, B):
    dotProduct = numpy.dot(A, B)
    magnitude_a = numpy.linalg.norm(A)
    magnitude_b = numpy.linalg.norm(B)
    
    return dotProduct / (magnitude_a * magnitude_b)

def top_k_results(documents, text, k = 3): 
    text_vector = get_embedding(text)
    results = []
    for doc in documents:
        score = cosine_similarity(doc["vector"], text_vector) 
        results.append({
            "score": score,
            "source": doc["source"],
            "text": doc["text"],
            "size": len(doc["text"])
        })
    
    results.sort(reverse=True, key = lambda result: result["score"])
    
    return results[:k]
        

def main():
    documents = walk_dir()
    documents = append_embeddings(documents)
    
    text = "what if any employee carelessly leaks the confidential info of the company?"
    
    for r in top_k_results(documents, text, 3):
        print(f" {r["score"]:.2f} - {r["source"]} - {r["size"]} characters")
    
main()