from pymongo import MongoClient
from langchain_openai import AzureOpenAIEmbeddings
import os
from dotenv import load_dotenv
import json
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores.azure_cosmos_db import (
    AzureCosmosDBVectorSearch,
    CosmosDBSimilarityType,
    CosmosDBVectorSearchType,
)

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

print("Azure OpenAI Embeddings 初始化成功！")

# Tiktoken Cache 設定
tiktoken_cache_dir = os.getenv("TIKTOKEN_CACHE_DIR", "./")
os.environ["TIKTOKEN_CACHE_DIR"] = tiktoken_cache_dir

# 驗證 Tiktoken Cache
assert os.path.exists(os.path.join(tiktoken_cache_dir, "9b5ad71b2ce5302211f9c61530b329a4922fc6a4"))

# 設定 JSON 檔案的路徑
json_file_path = os.getenv("JSON_FILE_PATH", "structured_pptx_data.json")

# 讀取 JSON 檔案
try:
    with open(json_file_path, "r", encoding="utf-8") as f:
        json_data = json.load(f)  # 將 JSON 解析為 Python 的資料結構
        print("成功讀取 JSON 檔案！")
except FileNotFoundError:
    print(f"檔案 {json_file_path} 不存在，請確認路徑是否正確。")
except json.JSONDecodeError as e:
    print(f"JSON 檔案格式錯誤: {e}")

# 假設 pptx_texts 是提取的文字內容字典
with open(json_file_path, "r", encoding="utf-8") as f:
    pptx_texts = json.load(f)

# 將文字轉換為 List[str]
documents = [item["description"] for item in pptx_texts if "description" in item]

# 分割文字並轉換為 Document 格式
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,  # chunk size (characters)
    chunk_overlap=0,  # chunk overlap (characters)
    add_start_index=True,  # track index in original document
)

all_chunks = []
for item in pptx_texts:
    if "description" in item:
        # 使用 create_documents 方法分割文字並自動生成 Document
        splits = text_splitter.create_documents(
            texts=[item["description"]],
            metadatas=[{
                "category": item.get("category", "Unknown"),
                "name": item.get("name", "Unknown")
            }]
        )
        all_chunks.extend(splits)

print(f"Split into {len(all_chunks)} sub-documents.")

# 初始化向量資料庫
vector_store = AzureCosmosDBVectorSearch.from_documents(
    documents=all_chunks,
    embedding=azure_openai_embeddings,
    collection=collection
)


num_lists = 100
dimensions = 1536
similarity_algorithm = CosmosDBSimilarityType.COS
kind = 'vector-ivf'
m = 16
ef_construction = 64

vector_store.create_index(
    num_lists, dimensions, similarity_algorithm, kind, m, ef_construction
)
