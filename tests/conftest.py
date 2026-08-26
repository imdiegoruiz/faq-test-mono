import os
from dotenv import load_dotenv

# Load .env variables for testing
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"), override=True)
