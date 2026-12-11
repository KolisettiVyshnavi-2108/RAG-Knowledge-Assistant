
import os
from dotenv import load_dotenv

# Load environment variables from the project root .env file
from src.config import BASE_DIR

load_dotenv(BASE_DIR / ".env")

# Read Cohere API key
COHERE_API_KEY = os.getenv("COHERE_API_KEY")
