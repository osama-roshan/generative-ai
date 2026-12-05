
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()

embedding = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001"
)

documents = [
    "Virat Kohli is an Indian cricketer known for his batting.",
    "Rohit Sharma is an Indian cricketer known for his batting.",
    "Jasprit Bumrah is an Indian fast bowler known for his unorthodox action and yorkers.",
    "MS Dhoni is a former Indian captain known for his leadership."
]

query = "tell me about virat kohli"

doc_embeddings = embedding.embed_documents(documents)

query_embedding = embedding.embed_query(query)

scores = cosine_similarity(
    [query_embedding],
    doc_embeddings
)[0]

best_match = max(
    enumerate(scores),
    key=lambda x: x[1]
)

print("Query:", query)
print("\nMost Similar Document:")
print(documents[best_match[0]])
print("\nSimilarity Score:", best_match[1])
