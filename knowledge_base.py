"""
RAG Knowledge Base Module
Builds a ChromaDB vector store from disease knowledge JSON
Uses sentence-transformers for embedding generation
"""

import json
import os
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

DATA_PATH = Path(__file__).parent.parent / "data" / "disease_knowledge.json"


class KnowledgeBase:
    def __init__(self, persist_directory: str = None):
        self.collection = None
        self.embedding_fn = None
        self._initialize(persist_directory)

    def _initialize(self, persist_directory: str = None):
        """Initialize ChromaDB collection with disease knowledge."""
        try:
            import chromadb
            from chromadb.utils import embedding_functions

            client = chromadb.Client()  # In-memory for speed

            self.embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
                model_name="all-MiniLM-L6-v2"
            )

            self.collection = client.get_or_create_collection(
                name="plant_diseases",
                embedding_function=self.embedding_fn,
                metadata={"hnsw:space": "cosine"}
            )

            # Only populate if empty
            if self.collection.count() == 0:
                self._populate_knowledge_base()

            logger.info(f"Knowledge base initialized with {self.collection.count()} entries.")
        except Exception as e:
            logger.error(f"Failed to initialize ChromaDB: {e}")
            self.collection = None

    def _populate_knowledge_base(self):
        """Load disease knowledge JSON and index into ChromaDB."""
        if not DATA_PATH.exists():
            logger.warning(f"Knowledge data not found at {DATA_PATH}")
            return

        with open(DATA_PATH, "r") as f:
            diseases = json.load(f)

        documents = []
        metadatas = []
        ids = []

        for disease in diseases:
            # Create rich text chunks for embedding
            chunks = [
                # Chunk 1: Overview
                f"Disease: {disease['disease']} on {disease['plant']}. {disease['description']} Causes: {disease['causes']}",
                # Chunk 2: Effects
                f"Effects of {disease['disease']} on {disease['plant']}: {disease['effects']}",
                # Chunk 3: Chemical treatments
                f"Chemical treatment for {disease['disease']}: " + ". ".join(disease.get('chemical_treatments', [])),
                # Chunk 4: Organic treatments
                f"Organic treatment for {disease['disease']}: " + ". ".join(disease.get('organic_treatments', [])),
                # Chunk 5: Prevention and risk
                f"Prevention of {disease['disease']}: " + ". ".join(disease.get('prevention', [])) +
                f". Risk factors: " + ". ".join(disease.get('risk_factors', [])),
            ]

            for i, chunk in enumerate(chunks):
                chunk_id = f"{disease['id']}_chunk_{i}"
                documents.append(chunk)
                ids.append(chunk_id)
                metadatas.append({
                    "disease_id": disease["id"],
                    "label": disease["label"],
                    "plant": disease["plant"],
                    "disease": disease["disease"],
                    "chunk_type": ["overview", "effects", "chemical", "organic", "prevention"][i],
                    "spray_frequency": disease.get("spray_frequency", ""),
                    "recovery_time": disease.get("recovery_time", "")
                })

        self.collection.add(
            documents=documents,
            metadatas=metadatas,
            ids=ids
        )
        logger.info(f"Indexed {len(documents)} knowledge chunks for {len(diseases)} diseases.")

    def retrieve(self, query: str, n_results: int = 5, filter_label: str = None) -> list[dict]:
        """
        Retrieve relevant knowledge chunks for a query.

        Args:
            query: Natural language query
            n_results: Number of results to return
            filter_label: Optional disease label to filter results

        Returns:
            List of matched documents with metadata
        """
        if self.collection is None:
            return []

        where = {"label": filter_label} if filter_label else None

        try:
            results = self.collection.query(
                query_texts=[query],
                n_results=min(n_results, self.collection.count()),
                where=where
            )

            retrieved = []
            for doc, meta, dist in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0]
            ):
                retrieved.append({
                    "content": doc,
                    "metadata": meta,
                    "relevance_score": round(1 - dist, 3)
                })

            return retrieved
        except Exception as e:
            logger.error(f"Retrieval error: {e}")
            return []

    def get_disease_entry(self, label: str) -> dict | None:
        """Get complete disease entry from JSON by label."""
        if not DATA_PATH.exists():
            return None

        with open(DATA_PATH, "r") as f:
            diseases = json.load(f)

        for disease in diseases:
            if disease["label"].lower().replace(" ", "_") == label.lower().replace(" ", "_"):
                return disease
            if label.lower() in disease["label"].lower():
                return disease

        return None
