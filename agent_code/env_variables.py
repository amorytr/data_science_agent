from dotenv import load_dotenv
import os

load_dotenv()
openai_api_key = os.getenv("OPENAI_API_KEY")
pinecone_api_key = os.getenv("PINECONE_API_KEY")
astra_api_endpoint = os.getenv("ASTRA_API_ENDPOINT")
astra_api_key = os.getenv("ASTRA_DB_APPLICATION_TOKEN")
unstructured_api_key = os.getenv("UNSTRUCTURED_API_KEY")



