from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage
import os
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from pymongo import MongoClient
from datetime import datetime, UTC
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel


load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")
mongodb_uri = os.getenv("MONGODB_URI")

client = MongoClient(mongodb_uri)
db = client["study_bot_db"]
collection = db["users"]

app = FastAPI()

class ChatRequest(BaseModel):
    user_id: str
    user_input: str

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   
    allow_methods=["*"],
    allow_headers=["*"],
    allow_credentials=True,
)


prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful study bot that provides concise and accurate answers to students questions."),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{input}")
])
llm = ChatGroq(
    api_key=groq_api_key,
    model_name="openai/gpt-oss-20b"
)
chain = prompt | llm


def get_user_history(user_id):
    chats = collection.find({"user_id": user_id}).sort("timestamp", 1)
    history = []

    for chat in chats:
        if "content" in chat:
            history.append({
                "role": chat["role"],
                "content": chat["content"]
            })
        elif "message" in chat:
            history.append({
                "role": chat["role"],
                "content": chat["message"]
            })

    return history

@app.get("/")
def home():
    return {"message": "Welcome to the Study Bot API!"}

@app.post("/chat")
def chat(request: ChatRequest):
    history = get_user_history(request.user_id)
    response = chain.invoke({"history": history, "input": request.user_input})
    
    collection.insert_one({"user_id": request.user_id, "role": "user", "content": request.user_input, "timestamp": datetime.now(UTC)})
    collection.insert_one({"user_id": request.user_id, "role": "assistant", "content": response.content, "timestamp": datetime.now(UTC)})
    
    return {"response": response.content}
