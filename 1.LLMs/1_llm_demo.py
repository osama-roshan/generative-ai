from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
import os

load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY")

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", google_api_key=api_key)

while True:
    question = input("Enter your question (type 'exit' to stop): ")
    if question.lower() == "exit":
        print("Goodbye!")
        break
    response = llm.invoke(question)
    print("Gemini:", response.text)
