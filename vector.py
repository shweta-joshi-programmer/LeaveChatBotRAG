import os
import pandas as pd
import uuid
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

def build_vector(csv_file="leave_balance_2025.csv"):
    embeddings = OllamaEmbeddings(model="mxbai-embed-large")

    if not os.path.exists(csv_file):
        raise FileNotFoundError(f"{csv_file} not found.")

    df = pd.read_csv(csv_file)
    docs = []
    for _, row in df.iterrows():
        # Clear, precise document format to reduce ambiguity
        text = (
            f"UserID: {row['UserID']}, "
            f"Name: {row['Name']}, "
            f"UsedLeaves: {int(row['UsedLeaves'])}, "
            f"RemainingLeaves: {int(row['RemainingLeaves'])}"
        )
        docs.append(text)

    vectorstore = Chroma.from_texts(
        docs,
        embedding=embeddings,
        collection_name=f"leaves_{uuid.uuid4().hex}",
    )
        #persist_directory=None)  # In-memory only
    return vectorstore