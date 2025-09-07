import os
import pandas as pd
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

PERSIST_DIR = "chroma_db"

def build_or_load_vector(csv_file= "leave_balance_2025.csv", persist_dir=PERSIST_DIR):
    embeddings = OllamaEmbeddings(model="mxbai-embed-large")

    if os.path.exists(persist_dir):
        return Chroma(persist_directory=persist_dir, embedding_function=embeddings)

    if not os.path.exists(csv_file):
        raise FileNotFoundError(f"{csv_file} not found.")

    df = pd.read_csv(csv_file)
    docs = []
    for _, row in df.iterrows():
        text = f"User {row['Name']} with UserID {row['UserID']} has used {row['UsedLeaves']} leaves and has {row['RemainingLeaves']} remaining."
        docs.append(text)

    vectorstore = Chroma.from_texts(docs, embedding=embeddings, persist_directory=persist_dir)
    return vectorstore
