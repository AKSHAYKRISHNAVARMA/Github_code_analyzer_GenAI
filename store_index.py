from src.helper import clone_repo, load_code_files, load_embeddings, split_documents
from dotenv import load_dotenv
import os
from langchain_chroma import Chroma
load_dotenv()
OPENAI_API_KEY=os.getenv("OPENAI_API_KEY")
os.environ["OPENAI_API_KEY"]=OPENAI_API_KEY

code_files=load_code_files("cloned_repos/")
split_codes=split_documents(code_files)
embeddings=load_embeddings()

vectordb=Chroma.from_documents(split_codes,embedding=embeddings,persist_directory="chroma_db")
