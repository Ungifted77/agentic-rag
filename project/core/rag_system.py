import uuid
# from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
import os
import config
from db.vector_db_manager import VectorDbManager
from db.parent_store_manager import ParentStoreManager
from document_chunker import DocumentChuncker
from rag_agent.tools import ToolFactory
from rag_agent.graph import create_agent_graph
from core.observability import Observability

class RAGSystem:

    def __init__(self, collection_name=config.CHILD_COLLECTION):
        self.collection_name = collection_name
        self.vector_db = VectorDbManager()
        self.parent_store = ParentStoreManager()
        self.chunker = DocumentChuncker()
        self.observability = Observability()
        self.agent_graph = None
        self.thread_id = str(uuid.uuid4())
        self.recursion_limit = config.GRAPH_RECURSION_LIMIT
        self._llm = None

    def initialize(self):
        self.vector_db.create_collection(self.collection_name)
        self._rebuild_graph()

    def _create_llm(self):
        # llm = ChatOllama(model=config.LLM_MODEL, temperature=config.LLM_TEMPERATURE)
        return ChatOpenAI(
            model=config.OPENAI_MODEL_NAME,
            temperature=config.LLM_TEMPERATURE,
            api_key=os.environ.get("KIMI_API_KEY"),
            base_url=config.OPENAI_BASE_URL,
            max_retries=config.LLM_MAX_RETRIES
        )

    def _rebuild_graph(self):
        collection = self.vector_db.get_collection(self.collection_name)
        self._llm = self._create_llm()
        tools = ToolFactory(collection).create_tools()
        self.agent_graph = create_agent_graph(self._llm, tools)

    def refresh_after_clear(self):
        self.vector_db.create_collection(self.collection_name)
        self._rebuild_graph()
        self.reset_thread()

    def get_kb_status(self):
        vector_status = self.vector_db.get_collection_status(self.collection_name)
        return {
            "collection_name": self.collection_name,
            "collection_exists": vector_status["exists"],
            "vector_points": vector_status["point_count"],
            "parent_files": self.parent_store.file_count()
        }

    def rotate_to_fresh_collection(self):
        self.collection_name = f"{config.CHILD_COLLECTION}_{uuid.uuid4().hex[:8]}"
        self.vector_db.create_collection(self.collection_name)
        self._rebuild_graph()
        self.reset_thread()

    def get_config(self):
        cfg = {"configurable": {"thread_id": self.thread_id}, "recursion_limit": self.recursion_limit}
        handler = self.observability.get_handler()
        if handler:
            cfg["callbacks"] = [handler]
        return cfg

    def reset_thread(self):
        try:
            self.agent_graph.checkpointer.delete_thread(self.thread_id)
        except Exception as e:
            print(f"Warning: Could not delete thread {self.thread_id}: {e}")
        self.thread_id = str(uuid.uuid4())
