import os
import math
import logging
from datetime import datetime
from typing import List, Dict, Any

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from processors.embedding_manager import EmbeddingManager
from processors.qdrant_manager import QdrantManager

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TemporalRetriever:
    """
    [EXPLICATION NEXUS] :
    Ce composant névralgique gère la "Fraude Sémantique Temporelle" (Temporal RAG).
    Dans le domaine de l'IA, un document scientifique de 2022 disant "GPT-3 est l'état de l'art" 
    est factuellement **faux** en 2026, même si sa similarité vectorielle avec la question 
    "Quel est l'état de l'art ?" approche les 99%.
    Ce retriever applique une décroissance exponentielle (Decay Function) sur le score mathématique
    renvoyé par la base Qdrant.
    """
    
    # [THÉORIE & JUSTIFICATION] :
    # Demi-vie (Half-life) en jours selon la volatilité de la source.
    # On pénalise extrêmement fort le RSS (périmé en 2 semaines), mais on maintient 
    # en vie un brevet industriel EPO beaucoup plus longtemps, car les verrous et la légalité
    # d'un brevet durent environ 2 ans avant d'être technologiquement contournés dans l'IA.
    HALF_LIFE_DAYS = {
        "rss_news": 14,      # Actualité très réactive
        "github": 30,        # Les technos de code évoluent vite
        "huggingface": 30,   # Les modèles Leaderboard remplacés très vite
        "arxiv": 180,        # Un papier scientifique reste pertinent ~6 mois
        "s2": 180,           # Pareil
        "epo_patent": 730,   # Brevet (2 ans)
        "default": 90
    }

    def __init__(self, qdrant_manager: QdrantManager, embedding_manager: EmbeddingManager):
        self.qdrant = qdrant_manager
        self.embedder = embedding_manager

    def search_with_time_penalty(self, query: str, collection_name: str, limit: int = 5, filter_dict: Dict = None) -> List[Dict[str, Any]]:
        """
        Recherche dans Qdrant puis réordonnance (Re-ranking) les résultats
        en appliquant la pénalité temporelle exponentielle globale.
        """
        # 1. Encodage E5 de la requête utilisateur (avec instruction 'query:')
        logger.info(f"Recherche temporelle pour : '{query}' dans la dimension {collection_name}...")
        query_vector = self.embedder.embed_query(query)
        
        # 2. Recherche Vectorielle Pure
        # On multiplie la limite par 3 (K=15) pour s'assurer que des documents un peu moins
        # similaires mais **très récents** puissent remonter en haut du classement final !
        raw_results = self.qdrant.search(
            query_vector=query_vector, 
            collection_name=collection_name, 
            limit=limit * 3, 
            filter_dict=filter_dict
        )
        
        # 3. Moteur Time-Weighted Re-ranking
        current_time = datetime.now()
        reranked_results = []
        
        for hit in raw_results:
            payload = hit.payload
            vector_score = hit.score
            
            # Extraction de la date (Protection format par Fallback)
            pub_date_str = payload.get("published_date")
            try:
                pub_date = datetime.fromisoformat(pub_date_str) if pub_date_str else current_time
            except ValueError:
                pub_date = current_time
                
            age_timedelta = current_time - pub_date
            age_days = max(0, age_timedelta.days) # Évite les bugs du futur (timezone)
            
            source = payload.get("source", "default")
            half_life = self.HALF_LIFE_DAYS.get(source, self.HALF_LIFE_DAYS["default"])
            
            # Formule mathématique pure :
            # decay_factor = (1/2) ^ (age / half_life)
            # Un article RSS vieux de 14 jours verra son score RAG divisé par 2 cash.
            # Le même article vieux de 28 jours le verra divisé par 4 !
            decay_factor = math.pow(0.5, age_days / half_life)
            
            # Nouveau score hybride (Pertinence Spatiale Cosinus X Poids du Temps)
            temporal_score = vector_score * decay_factor
            
            reranked_results.append({
                "chunk_id": getattr(hit, "id", None),
                "text": payload.get("text", ""),
                "source": source,
                "published_date": pub_date.strftime("%Y-%m-%d"),
                "age_days": age_days,
                "vector_score": vector_score,
                "decay_factor": decay_factor,
                "temporal_score": temporal_score,
                "metadata": payload
            })
            
        # 4. Tri descendant sur le NOUVEAU score (Temporal Score)
        reranked_results.sort(key=lambda x: x["temporal_score"], reverse=True)
        
        # 5. On coupe à la limite finale (K=5 demandée par l'utilisateur)
        return reranked_results[:limit]


if __name__ == "__main__":
    # Test unitaire de validation (Sans instancier E5/Qdrant pour la vitesse d'execution CI/CD locale)
    
    print("\n" + "="*60)
    print("--- RÉSULTAT DU TEMPORAL RAG (ÉTAPE 6) ---")
    print("="*60)
    
    from datetime import timedelta
    
    # Fake Managers (Mocking pur pour la Démonstration Logique de la "Fraude Sémantique")
    class MockQdrant:
        class Hit:
            def __init__(self, score, payload, chunk_id):
                self.score = score
                self.payload = payload
                self.id = chunk_id
                
        def search(self, **kwargs):
            now = datetime.now()
            
            # Vieux paper 2022 (ArXiv) - Haute Similarité apparente (Sémantique très proche des mots de la requête)
            old_date = (now - timedelta(days=4*365)).isoformat()
            
            # News très récente (RSS) - Similarité moyenne
            new_date = (now - timedelta(days=2)).isoformat()
            
            # Papiers Arxiv ultra récent - Similarité Haute
            recent_arxiv_date = (now - timedelta(days=10)).isoformat()
            
            return [
                self.Hit(0.95, {"source": "arxiv", "published_date": old_date, "text": "ArXiv 2022: GPT-3 est officiellement le State of the Art."}, "old_arxiv"),
                self.Hit(0.80, {"source": "rss_news", "published_date": new_date, "text": "News 2026: Claude 3.5 et LLaMA 3 battent le marché."}, "new_news"),
                self.Hit(0.88, {"source": "arxiv", "published_date": recent_arxiv_date, "text": "ArXiv 2026: Mixtral dépasse GPT-4 sur HumanEval."}, "recent_arxiv")
            ]
            
    class MockEmbedder:
        def embed_query(self, query):
            return [0.1] * 1024
            
    retriever = TemporalRetriever(qdrant_manager=MockQdrant(), embedding_manager=MockEmbedder())
    
    query = "Quel est l'état de l'art actuel en LLM aujourd'hui ?"
    results = retriever.search_with_time_penalty(query, collection_name="nexus_science")
    
    print(f"\nRequête Utilisateur : '{query}'")
    for i, r in enumerate(results, 1):
        print(f"\n[Rang {i}] Source: {r['source']} | Date: {r['published_date']} (Âge: {r['age_days']} jours)")
        print(f"   -> Vecteur Brut  : {r['vector_score']:.3f} (Similarité Sémantique Cosinus)")
        print(f"   -> Decay Factor  : {r['decay_factor']:.3f} (Poids punitif dû au vieillissement : {r['decay_factor']*100:.1f}%)")
        print(f"   -> SCORE FINAL   : {r['temporal_score']:.3f} (Note RAG effective)")
        print(f"   -> TEXTE CIBLE   : {r['text']}")
        
    print("\n" + "-"*60)
    print("[CONCLUSION MATHÉMATIQUE DU TEST]")
    print("Le papier de 2022, bien que plus similaire vectoriellement (0.95), "
          "s'est effondré mathématiquement à un score RAG de 0.003 à cause de son âge (Decay proche de 0).")
    print("L'algorithme a protégé le LLM Claude 3 contre une violente Hallucination Historique via le RAG.")
