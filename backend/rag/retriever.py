
"""RAG retriever with Qdrant Cloud support."""

import logging

from llama_index.core import VectorStoreIndex, Settings
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client import AsyncQdrantClient

from backend.core.config import settings

logger = logging.getLogger(__name__)


class RAGRetriever:

    def __init__(self):
        self.client = None
        self._initialized = False

    async def _init(self):
        """Initialize Qdrant Cloud and embedding model."""

        if self._initialized:
            return

        if not settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY is not configured")

        self.client = AsyncQdrantClient(
            url=settings.qdrant_url,
            api_key=settings.qdrant_api_key or None,
        )

        embed_model = OpenAIEmbedding(
            model="text-embedding-3-large",
            api_key=settings.openai_api_key,
            dimensions=3072,
        )

        Settings.embed_model = embed_model
        self._initialized = True

    async def retrieve(
        self,
        query: str,
        top_k: int = 5,
        collection: str | None = None,
        score_threshold: float = 0.7,
    ) -> list[dict]:
        """Retrieve relevant documents from Qdrant."""

        if not query.strip():
            return []

        await self._init()

        collection_name = collection or settings.qdrant_collection

        vector_store = QdrantVectorStore(
            aclient=self.client,
            collection_name=collection_name,
        )

        index = VectorStoreIndex.from_vector_store(
            vector_store=vector_store,
        )

        retriever = VectorIndexRetriever(
            index=index,
            similarity_top_k=max(top_k * 2, top_k),
        )

        nodes = await retriever.aretrieve(query)

        results = []

        for node in nodes:
            score = node.score

            if score is not None and score >= score_threshold:
                results.append({
                    "text": node.text,
                    "score": score,
                    "source": node.metadata.get(
                        "file_name", "unknown"
                    ),
                    "metadata": node.metadata,
                    "node_id": node.node_id,
                })

        results.sort(
            key=lambda item: item["score"],
            reverse=True,
        )

        return results[:top_k]

    async def close(self):
        """Close Qdrant connection."""

        if self.client is not None:
            await self.client.close()
            self.client = None
            self._initialized = False
