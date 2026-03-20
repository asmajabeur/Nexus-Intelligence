import os
import json
import logging
import requests
from typing import List
from datetime import datetime
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from config import settings

from collectors.arxiv_connector import NexusDocument

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SemanticScholarConnector:
    """
    [EXPLICATION NEXUS] : 
    Connecteur pour l'API Semantic Scholar Graph.
    Capital pour l'Étape 7 (GraphRAG) car il fournit nativement le "Citation Count" 
    et, plus tard, les arêtes reliant les papiers avec l'endpoint /references.
    Il fournit également un 'tldr' (résumé sémantique généré par IA) souvent 
    plus pertinent pour la recherche vectorielle qu'un long abstract brut.
    """
    def __init__(self):
        self.base_url = settings.S2_API_URL
        self.cache_dir = settings.CACHE_DIR
        self.headers = {}
        
        # [THÉORIE & JUSTIFICATION] : 
        # L'API publique de S2 n'autorise que de légers envois (100 reqs / 5 min). 
        # Pour une indexation de grande échelle dans Qdrant/Neo4j sans timeout d'Airflow, 
        # le passage d'une S2_API_KEY gratuite est indispensable via le header 'x-api-key'.
        if settings.S2_API_KEY:
            self.headers["x-api-key"] = settings.S2_API_KEY
            
        os.makedirs(self.cache_dir, exist_ok=True)
        
    # [THÉORIE & JUSTIFICATION] : 
    # S2 retourne un 429 Too Many Requests très stricte. On augmente le "min wait" 
    # de Tenacity à 4s (contre 2s sur arXiv) pour forcer un goulot de ralentissement 
    # et assurer la résilience de la pipeline.
    @retry(
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=2, min=4, max=60),
        retry=retry_if_exception_type(requests.exceptions.RequestException)
    )
    def fetch_papers(self, query: str = "Retrieval Augmented Generation", limit: int = 10) -> List[NexusDocument]:
        """
        Recherche des papiers scientifiques sur la Graph API (basé sur un mot-clé).
        """
        search_url = f"{self.base_url}/paper/search"
        
        # Champs requis pour Nexus et GraphRAG: 
        # paperId (clé Neo4j), citationCount (score de popularité), tldr (embedding ultra-dense)
        fields = "paperId,title,abstract,authors,year,citationCount,tldr,publicationDate,url"
        
        params = {
            "query": query,
            "limit": limit,
            "fields": fields
        }
        
        logger.info(f"Appel Semantic Scholar API: {params}")
        response = requests.get(search_url, headers=self.headers, params=params, timeout=settings.REQUEST_TIMEOUT)
        
        if response.status_code == 429:
            logger.warning("HTTP 429: Rate limit dépassé sur Semantic Scholar. Tenacity va backoffer (attendre longuement).")
            
        response.raise_for_status()
        
        data = response.json()
        return self._parse_json(data.get("data", []))
        
    def _parse_json(self, papers_data: List[dict]) -> List[NexusDocument]:
        documents = []
        for item in papers_data:
            try:
                paper_id = item.get("paperId", "")
                title = item.get("title", "Sans titre")
                
                # Le TLDR S2 est une pure mine d'or pour un système RAG : plus court et d'une sémantique riche.
                tldr_obj = item.get("tldr")
                tldr = tldr_obj.get("text", "") if tldr_obj else ""
                abstract = item.get("abstract") or tldr or "Abstract non disponible."
                
                citation_count = item.get("citationCount", 0)
                
                # S2 peut parfois envoyer un format publicationDate précis (YYYY-MM-DD), sinon on se base sur l'année.
                pub_date_str = item.get("publicationDate")
                if pub_date_str:
                    try:
                        published_date = datetime.strptime(pub_date_str, "%Y-%m-%d")
                    except ValueError:
                        published_date = datetime.now()
                else:
                    year = item.get("year")
                    published_date = datetime(year, 1, 1) if year else datetime.now()
                
                authors_list = item.get("authors", [])
                authors = [a.get("name") for a in authors_list if a.get("name")]
                
                url = item.get("url") or f"https://www.semanticscholar.org/paper/{paper_id}"
                
                doc = NexusDocument(
                    doc_id=f"s2_{paper_id}",
                    source="semantic_scholar",
                    title=title,
                    # Stratégie NEXUS : Injecter en priorité le TLDR généré par IA dans l'abstract.
                    abstract=tldr if tldr else abstract, 
                    content=abstract,
                    authors=authors,
                    url=url,
                    published_date=published_date,
                    categories=["computer science", "artificial intelligence"], 
                    metadata={
                        "citationCount": citation_count,
                        "paperId_raw": paper_id,
                        "has_tldr": bool(tldr)
                    }
                )
                documents.append(doc)
            except Exception as e:
                logger.error(f"Erreur parsing document Semantic Scholar {item.get('paperId')}: {e}")
                
        return documents

    def save_to_cache(self, documents: List[NexusDocument], filename: str):
        filepath = os.path.join(self.cache_dir, filename)
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump([doc.model_dump(mode='json') for doc in documents], f, ensure_ascii=False, indent=2)
        logger.info(f"{len(documents)} documents sauvegardés dans {filepath}")

if __name__ == "__main__":
    connector = SemanticScholarConnector()
    print("Récupération de 5 papiers majeurs sur 'Retrieval Augmented Generation' via S2...")
    papers = connector.fetch_papers(query="Retrieval Augmented Generation", limit=5)
    
    for i, paper in enumerate(papers, 1):
        print(f"\n--- Titre : {paper.title} ---")
        print(f"Citations : {paper.metadata.get('citationCount')} 📈")
        abstract_preview = (paper.abstract[:150] + "...") if paper.abstract else ""
        print(f"TLDR / Abs: {abstract_preview}")
        print(f"Date      : {paper.published_date.strftime('%Y-%m-%d')}")
        
    if papers:
        connector.save_to_cache(papers, "s2_sample.json")
        print(f"\nExtraction Semantic Scholar réussie et sauvegardée localement.")
