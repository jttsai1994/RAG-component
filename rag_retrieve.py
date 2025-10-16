from pymongo import MongoClient
from langchain_community.vectorstores.azure_cosmos_db import AzureCosmosDBVectorSearch
from langchain_openai import AzureOpenAIEmbeddings
from langchain_azure_ai.chat_models import AzureAIChatCompletionsModel
from langchain import hub
from langgraph.graph import START, StateGraph
from typing_extensions import List, TypedDict
from langchain_core.documents import Document
import os
from dotenv import load_dotenv

# 載入環境變數
load_dotenv()

# MongoDB 連線設定
mongo_connection_string = os.getenv("MONGO_CONNECTION_STRING")
mongo_client = MongoClient(mongo_connection_string)
database_name = os.getenv("MONGO_DATABASE_NAME", "WeeklyReport")
db = mongo_client[database_name]
collection_name = os.getenv("MONGO_COLLECTION_NAME", "reports")
collection = db[collection_name]

# Azure OpenAI Embeddings 設定
endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
model_name = os.getenv("AZURE_OPENAI_MODEL_NAME", "text-embedding-3-small")
deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT", "text-embedding-3-small")
api_version = os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-01")
azure_openai_embeddings = AzureOpenAIEmbeddings(
    model=model_name,
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    azure_endpoint=endpoint,
    openai_api_version=api_version
)

# Azure AI Chat Model 設定
model = AzureAIChatCompletionsModel(
    endpoint=os.getenv("AZURE_AI_CHAT_ENDPOINT"),
    credential=os.getenv("AZURE_AI_CHAT_CREDENTIAL"),
    model=os.getenv("AZURE_AI_CHAT_MODEL", "gpt-4.1"),
)

# Tiktoken Cache 設定
tiktoken_cache_dir = os.getenv("TIKTOKEN_CACHE_DIR", "./")
os.environ["TIKTOKEN_CACHE_DIR"] = tiktoken_cache_dir

# Prompt 設定
prompt = hub.pull("rlm/rag-prompt")

# 定義 State 類型
class State(TypedDict):
    question: str
    context: List[Document]
    answer: str

# 定義 RAG 流程
def retrieve(state: State):
    retrieved_docs = vector_store.similarity_search(state["question"], k=10)
    return {"context": retrieved_docs}

def generate(state: State):
    docs_content = "\n\n".join(doc.page_content for doc in state["context"])
    messages = prompt.invoke({"question": state["question"], "context": docs_content})
    response = model.invoke(messages)
    return {"answer": response.content}

# 編譯 RAG 流程
graph_builder = StateGraph(State).add_sequence([retrieve, generate])
graph_builder.add_edge(START, "retrieve")
graph = graph_builder.compile()

# 初始化向量資料庫
vector_store: AzureCosmosDBVectorSearch = AzureCosmosDBVectorSearch.from_connection_string(
    connection_string=mongo_connection_string,
    namespace=f"{database_name}.{collection_name}",
    embedding=azure_openai_embeddings,
)

# 定義查詢函數
def process_rag_query(user_query: str) -> str:
    """
    處理 RAG 查詢，返回生成的答案。
    """
    response = graph.invoke({"question": user_query})
    return response.get("answer", "No answer generated.")