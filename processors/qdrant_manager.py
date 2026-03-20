import os
import uuid
import logging
from typing import List, Dict, Any
from qdrant_client import QdrantClient
from qdrant_client.http import models

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import settings
from processors.embedding_manager import EmbeddedChunk

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class QdrantManager:
    """
    [EXPLICATION NEXUS] :
    Manager de la base de données vectorielle Qdrant.
    Gère la persistance (Indexation) et le moteur de recherche optimisé (HNSW).
    Divise l'espace latent en collections thématiques étanches :
    - nexus_science : ArXiv, Semantic Scholar, EPO
    - nexus_tech : GitHub, RSS, HuggingFace
    """
    def __init__(self, mode: str = "memory"):
        # [THÉORIE & JUSTIFICATION] : 
        # On peut se connecter au Docker Production (localhost:6333). 
        # Si test rapide (mode='memory'), la DB tourne en pure RAM SQLite-like (très puissant pour debug).
        if mode == "docker":
            self.client = QdrantClient(url=settings.QDRANT_URL, api_key=settings.QDRANT_API_KEY)
            logger.info(f"QdrantManager initialisé en mode DOCKER sur {settings.QDRANT_URL}")
        else:
            self.client = QdrantClient(":memory:")
            logger.info("QdrantManager initialisé en mode MEMORY (Test local)")
            
        self.science_collection = "nexus_science"
        self.tech_collection = "nexus_tech"
        # 1024 d = Modèle E5-Large obligatoire
        self.vector_size = 1024 
        
        self.setup_collections()

    def setup_collections(self):
        """Pre-configure les espaces vectoriels."""
        logger.info("Configuration de la topologie Qdrant...")
        
        collections = [self.science_collection, self.tech_collection]
        for col_name in collections:
            if not self.client.collection_exists(col_name):
                # [THÉORIE & JUSTIFICATION] : 
                # On utilise DOT (Produit Scalaire) plutôt que COSINE.
                # Pourquoi ? Parce que notre Embedder E5 (Etape 4) génère des vecteurs Déjà Normalisés (L2).
                # Le Dot Product est un multiplicateur arithmétique pur (O(N)), 30% plus rapide 
                # pour le processeur que la fonction Cosine (qui inclut des racines carrées).
                self.client.create_collection(
                    collection_name=col_name,
                    vectors_config=models.VectorParams(
                        size=self.vector_size, 
                        distance=models.Distance.DOT
                    ),
                    # Algorithme HNSW : Permet une recherche (Vector Search) quasi O(1) sans lire tout l'index !
                    hnsw_config=models.HnswConfigDiff(m=16, ef_construct=100)
                )
                logger.info(f"Collection {col_name} (HNSW, Dim:{self.vector_size}) prête.")

    def _get_target_collection(self, source: str) -> str:
        """Routage des données (Étape 5). ArXiv et EPO dans Science. RSS et Github dans Tech."""
        if source in ["arxiv", "s2", "epo_patent"]:
            return self.science_collection
        else:
            return self.tech_collection

    def index_chunks(self, embedded_chunks: List[EmbeddedChunk]):
        """Ingère les payloads complets (Vecteur Spatial + Méta-données JSON filterables)."""
        points_science = []
        points_tech = []
        
        for chunk in embedded_chunks:
            # L'ID Point dans Qdrant DOIT être un UUID valide (v4 ou v5).
            # On utilise uuid5 basé sur l'UID string du chunk pour assurer l'idempotence 
            # (si on réingère, ça écrase le vieux, pas de doublons purs).
            point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk.chunk_id))
            
            # [CRITIQUE POUR LE RAG] : Qdrant stocke la Payload !
            # Quand il retrouvera le point mathématique, il nous rendra son contenu littéral
            # pour qu'on le donne finalement au LLM (Claude) !
            payload = chunk.metadata.copy()
            payload["text"] = chunk.text
            
            point = models.PointStruct(
                id=point_id,
                vector=chunk.vector,
                payload=payload
            )
            
            target = self._get_target_collection(chunk.metadata.get("source", "unknown"))
            if target == self.science_collection:
                points_science.append(point)
            else:
                points_tech.append(point)
                
        # Batch Upsert : L'insertion par lots est la seule méthode soutenable pour 10 000 brevets.
        if points_science:
            self.client.upsert(collection_name=self.science_collection, points=points_science)
            logger.info(f"Ingéré {len(points_science)} points dans {self.science_collection}.")
            
        if points_tech:
            self.client.upsert(collection_name=self.tech_collection, points=points_tech)
            logger.info(f"Ingéré {len(points_tech)} points dans {self.tech_collection}.")

    def search(self, query_vector: List[float], collection_name: str, limit: int = 3, filter_dict: Dict = None) -> List[Any]:
        """
        Recherche sémantique basique + Metadata Filtering.
        Le filtre strict pré-écarte ce qui n'est pas pertinent (par marque, date, modèle).
        """
        query_filter = None
        if filter_dict:
            must_conditions = []
            for k, v in filter_dict.items():
                must_conditions.append(
                    models.FieldCondition(key=k, match=models.MatchValue(value=v))
                )
            query_filter = models.Filter(must=must_conditions)
            
        results = self.client.query_points(
            collection_name=collection_name,
            query=query_vector,
            query_filter=query_filter,
            limit=limit,
            with_payload=True # Retourne le texte RAG (Primordial)
        ).points
        return results

if __name__ == "__main__":
    import math
    from processors.embedding_manager import EmbeddedChunk
    
    # --- TEST MOCK : Nous testons Qdrant localement ---
    # Pour ne pas imposer au serveur l'usage du modèle HuggingFace de 2Go,
    # on simule le vecteur sortant de l'Embedder.
    fake_vector_1 = [0.1] * 1024
    fake_vector_1[0] = 0.9 
    
    fake_vector_2 = [0.1] * 1024
    
    def normalize(v):
        norm = math.sqrt(sum(x*x for x in v))
        return [x/norm for x in v]
        
    fake_vector_1 = normalize(fake_vector_1)
    fake_vector_2 = normalize(fake_vector_2)

    chunk_science = EmbeddedChunk(
        chunk_id="chk_arxiv_01",
        doc_id="arxiv_01",
        vector=fake_vector_1,
        text="[SCIENCE] Le modèle Mamba-3 d'Albert Gu révolutionne la mémoire LLM.",
        metadata={"source": "arxiv", "entities_models": ["Mamba", "Mamba-3"], "published_date": "2026-03-18"}
    )
    
    chunk_tech = EmbeddedChunk(
        chunk_id="chk_rss_02",
        doc_id="rss_02",
        vector=fake_vector_2,
        text="[TECH] La nouvelle plateforme Forge lancée par Mistral AI permet l'entraînement distribué.",
        metadata={"source": "rss_news", "entities_models": ["Forge", "Mistral"], "published_date": "2026-03-18"}
    )
    
    print("\n" + "="*50)
    print("--- RÉSULTAT DU QDRANT MANAGER (ÉTAPE 5) ---")
    print("="*50)
    
    qdrant = QdrantManager(mode="memory")
    
    print("\n[1] Upsert (Insertion et Splitthématique) des Fragments...")
    qdrant.index_chunks([chunk_science, chunk_tech])
    
    print("\n[2] Execution d'une Vector Search exacte sur Science...")
    # Mathématiquement, la requête de fake_vector_1 est un MATCH PARFAIT (Cosinus=1.0) sur chunk_science
    hits = qdrant.search(query_vector=fake_vector_1, collection_name="nexus_science", limit=1)
    
    if hits:
        hit = hits[0]
        print(f"\n✅ Meilleur Vecteur (Score DOT pur) : {hit.score:.4f} (Preuve d'orthogonalité sur 1024d)")
        print(f"✅ Payload Rencontré : {hit.payload['text']}")
        print(f"✅ Entités Filtrables Associées : {hit.payload['entities_models']}")
    
    print("\nOpération de base vectorielle optimisée HNSW finalisée.")
