from git import Repo
from langchain_text_splitters import Language
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders.generic import GenericLoader
from langchain_community.document_loaders.parsers import LanguageParser
from langchain_openai import OpenAIEmbeddings
import os

def clone_repo(repo_url):
    os.makedirs("cloned_repos", exist_ok=True)
    repo_path="cloned_repos/" 
    Repo.clone_from(repo_url, to_path=repo_path)

def load_code_files(repo_path):
    loader = GenericLoader.from_filesystem(
        repo_path,
        glob="**/*.*",
        suffixes=[".py"],
        parser=LanguageParser(language=Language.PYTHON)
    )
    documents = loader.load()
    return documents

def split_documents(documents):
    text_splitter = RecursiveCharacterTextSplitter.from_language(
        language=Language.PYTHON,
        chunk_size=500,
        chunk_overlap=100,
    )
    split_docs = text_splitter.split_documents(documents)
    return split_docs
def load_embeddings():
    embeddings = OpenAIEmbeddings(disallowed_special=())
    return embeddings