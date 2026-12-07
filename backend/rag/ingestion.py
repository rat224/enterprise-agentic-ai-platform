
"""Document ingestion pipeline using LlamaIndex."""

import logging
from pathlib import Path

from llama_index.core import SimpleDirectoryReader, Settings
from llama_index.core.node_parser import SemanticSplitterNodeParser
from llama_index.core.ingestion import IngestionPipeline
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client import AsyncQdrantClient

from backend.core.config import settings

logger = logging.getLogger(__name__)


async def get_qdrant_client() -> AsyncQdrantClient:
    """Create an asynchronous Qdrant client."""

    return AsyncQdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key or None,
    )


async def ingest_documents(
    source_path: str,
    collection_name: str | None = None,
    metadata: dict | None = None,
) -> dict:
    """
    Ingest documents from a directory or file into Qdrant.
    Uses semantic chunking.
    """

    path = Path(source_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Source path does not exist: {source_path}"
        )

    collection = collection_name or settings.qdrant_collection

    logger.info(
        "Ingesting documents from %s into '%s'",
        source_path,
        collection,
    )

    if not settings.openai_api_key:
        raise ValueError("OPENAI_API_KEY is not configured")

    embed_model = OpenAIEmbedding(
        model="text-embedding-3-large",
        api_key=settings.openai_api_key,
        dimensions=3072,
    )

    Settings.embed_model = embed_model

    client = await get_qdrant_client()

    vector_store = QdrantVectorStore(
        aclient=client,
        collection_name=collection,
        enable_hybrid=True,
    )

    try:
        splitter = SemanticSplitterNodeParser(
            buffer_size=1,
            breakpoint_percentile_threshold=95,
            embed_model=embed_model,
        )

        pipeline = IngestionPipeline(
            transformations=[splitter],
            vector_store=vector_store,
        )

        if path.is_dir():
            reader = SimpleDirectoryReader(
                input_dir=str(path),
                recursive=True,
                filename_as_id=True,
            )
        else:
            reader = SimpleDirectoryReader(
                input_files=[str(path)],
                filename_as_id=True,
            )

        documents = reader.load_data()

        if not documents:
            raise ValueError("No documents found at the source path")

        if metadata:
            for document in documents:
                document.metadata.update(metadata)

        nodes = await pipeline.arun(documents=documents)

        logger.info(
            "Ingested %s chunks from %s documents",
            len(nodes),
            len(documents),
        )

        return {
            "documents_processed": len(documents),
            "chunks_created": len(nodes),
            "collection": collection,
        }

    finally:
        await client.close()
