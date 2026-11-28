import os
import numpy
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(base_url=os.getenv("BASE_URL"), api_key=os.getenv("API_KEY"))
    
def get_embedding(text):
    response = client.embeddings.create(
    model=os.getenv("EMBED_MODEL"),
    input=text)
    return response.data[0].embedding
    
def cosine_similarity(A, B):
    dotProduct = numpy.dot(A, B)
    magnitude_a = numpy.linalg.norm(A)
    magnitude_b = numpy.linalg.norm(B)
    
    return dotProduct / (magnitude_a * magnitude_b)

text1 = "Python is a good programming language"
text2 = "I love coding in python"
text3 = "i eat apples every morning"

embeddings = [
    get_embedding(text=text1),
    get_embedding(text=text2),
    get_embedding(text=text3)
]

print(f"0:1 -> {cosine_similarity(embeddings[0], embeddings[1])}")
print(f"0:2 -> {cosine_similarity(embeddings[0], embeddings[2])}")
print(f"1:2 -> {cosine_similarity(embeddings[1], embeddings[2])}")












