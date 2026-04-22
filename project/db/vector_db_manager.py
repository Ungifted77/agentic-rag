import time
from typing import Dict

import config
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import FastEmbedSparse, QdrantVectorStore, RetrievalMode
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels


class VectorDbManager:
    __client: QdrantClient
    __dense_embeddings: HuggingFaceEmbeddings
    __sparse_embeddings: FastEmbedSparse

    def __init__(self):
        self.__client = QdrantClient(path=config.QDRANT_DB_PATH)
        self.__dense_embeddings = HuggingFaceEmbeddings(model_name=config.DENSE_MODEL)
        self.__sparse_embeddings = FastEmbedSparse(model_name=config.SPARSE_MODEL)

    def create_collection(self, collection_name: str) -> None:
        if self.__client.collection_exists(collection_name):
            print(f"Collection already exists: {collection_name}")
            return

        print(f"Creating collection: {collection_name}...")
        self.__client.create_collection(
            collection_name=collection_name,
            vectors_config=qmodels.VectorParams(
                size=len(self.__dense_embeddings.embed_query("test")),
                distance=qmodels.Distance.COSINE,
            ),
            sparse_vectors_config={config.SPARSE_VECTOR_NAME: qmodels.SparseVectorParams()},
        )
        print(f"Collection created: {collection_name}")

    def delete_collection(self, collection_name: str) -> None:
        if not self.__client.collection_exists(collection_name):
            return

        print(f"Removing existing Qdrant collection: {collection_name}")
        try:
            self.__client.delete_collection(collection_name)
        except Exception as exc:
            raise RuntimeError(f"Delete collection request failed for '{collection_name}': {exc}") from exc

        # Wait until metadata reflects the deletion.
        for _ in range(20):
            if not self.__client.collection_exists(collection_name):
                break
            time.sleep(0.1)

        if self.__client.collection_exists(collection_name):
            # On Windows local mode, delete_collection may fail under sqlite file lock.
            # Fall back to deleting all points in-place so clear-all can still succeed.
            self._delete_all_points(collection_name)
            remaining = self.get_collection_point_count(collection_name)
            if remaining != 0:
                raise RuntimeError(
                    f"Collection '{collection_name}' still has {remaining} points after fallback clear"
                )
            print(f"Collection reset by deleting all points: {collection_name}")
            return

        print(f"Collection deleted: {collection_name}")

    def _delete_all_points(self, collection_name: str, batch_size: int = 1000) -> None:
        while True:
            points, _ = self.__client.scroll(
                collection_name=collection_name,
                limit=batch_size,
                with_payload=False,
                with_vectors=False,
            )
            if not points:
                break

            ids = [p.id for p in points]
            self.__client.delete(
                collection_name=collection_name,
                points_selector=qmodels.PointIdsList(points=ids),
                wait=True,
            )

    def collection_exists(self, collection_name: str) -> bool:
        return self.__client.collection_exists(collection_name)

    def get_collection_point_count(self, collection_name: str) -> int:
        if not self.__client.collection_exists(collection_name):
            return 0
        result = self.__client.count(collection_name=collection_name, exact=True)
        return int(result.count)

    def get_collection_status(self, collection_name: str) -> Dict[str, int | bool]:
        exists = self.collection_exists(collection_name)
        return {
            "exists": exists,
            "point_count": self.get_collection_point_count(collection_name) if exists else 0,
        }

    def get_collection(self, collection_name: str) -> QdrantVectorStore:
        if not self.__client.collection_exists(collection_name):
            raise RuntimeError(
                f"Collection '{collection_name}' does not exist. Create it before querying."
            )
        return QdrantVectorStore(
            client=self.__client,
            collection_name=collection_name,
            embedding=self.__dense_embeddings,
            sparse_embedding=self.__sparse_embeddings,
            retrieval_mode=RetrievalMode.HYBRID,
            sparse_vector_name=config.SPARSE_VECTOR_NAME,
        )
