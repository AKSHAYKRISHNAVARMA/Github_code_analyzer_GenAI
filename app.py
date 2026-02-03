from flask import Flask, render_template, jsonify, request
from src.helper import load_embeddings, clone_repo
from dotenv import load_dotenv
import os
from langchain_openai import ChatOpenAI
from langchain_classic.memory import ConversationSummaryMemory
from langchain_classic.chains import ConversationalRetrievalChain
from langchain_chroma import Chroma

app=Flask(__name__)

load_dotenv()

OPENAI_API_KEY=os.getenv("OPENAI_API_KEY")
os.environ["OPENAI_API_KEY"]=OPENAI_API_KEY
embeddings=load_embeddings()
persistance_directory="chroma_db"
vectordb=Chroma(persist_directory=persistance_directory, embedding_function=embeddings)

llm=ChatOpenAI()
memory=ConversationSummaryMemory(llm=llm, memory_key="chat_history", return_messages=True)
qa=ConversationalRetrievalChain.from_llm(llm, retriever=vectordb.as_retriever(search_type="mmr",search_kwargs={"k": 5}), memory=memory)


@app.route("/",methods=["GET","POST"])
def index():
    return render_template("index.html")
@app.route("/chatbot",methods=["GET","POST"])
def chatbot():
    if request.method=="POST":
        user_input=request.form["question"]
        clone_repo(user_input)
        os.system("python store_index.py")
    return jsonify({"response":str(user_input)})

@app.route("/get", methods=["GET","POST"])
def chat():
    msg=request.form["msg"]
    print(msg)
    if msg=="clear":
        os.system("rm -rf cloned_repos/")
    result=qa(msg)
    print(result['answer'])
    return str(result['answer'])

if __name__=="__main__":
    app.run(debug=True)
