
import os
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings

# Load environment variables
load_dotenv()

def get_embedding_model():

    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        raise ValueError("OPENAI_API_KEY not found in .env")

    model_name = os.getenv(
        "EMBEDDING_MODEL",
        "text-embedding-3-small"
    )

    embeddings = OpenAIEmbeddings(
        model=model_name,
        api_key=api_key
    )

    return embeddings


def generate_embedding(text: str):

    embeddings = get_embedding_model()

    vector = embeddings.embed_query(text)

    return vector


if __name__ == "__main__":

    sample_text = (
        "Jarvis helps citizens understand "
        "government schemes and policies."
    )

    print("\nJARVIS EMBEDDING TEST")
    print("=" * 40)

    vector = generate_embedding(sample_text)

    print("Embedding generated successfully!")
    print("Vector dimensions:", len(vector))
    print("First 5 values:", vector[:5])
