import os
import json
import logging
import requests
import xml.etree.ElementTree as ET
from typing import List, Dict, Any, Optional
from datetime import datetime
from pydantic import BaseModel, Field
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from config import settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# [EXPLICATION NEXUS] :
# C'est la pierre angulaire des données. L'objectif est que le reste 
# de l'application (Chunking, Embedding, Qdrant) ne sache JAMAIS 
# d'où vient la donnée. Qu'il s'agisse d'un brevet, d'un papier ou d'un 
# modèle HF, tout devient un "NexusDocument".
class NexusDocument(BaseModel):
    """Schéma de document universel pour toutes les sources de NEXUS"""
    doc_id: str
    source: str
    title: str
    abstract: str
    content: str  
    authors: List[str]
    url: str
    published_date: datetime
    categories: List[str]
    metadata: Dict[str, Any] = Field(default_factory=dict)

class ArxivConnector:
    """
    [EXPLICATION] : 
    Connecteur spécialisé pour récupérer les papiers de recherche sur arXiv.
    Nous utilisons des requêtes HTTP directes avec 'requests' couplé à 'tenacity'
    pour gérer les limites de l'API publiquement sans casser le pipeline Airflow.
    """
    def __init__(self):
        self.base_url = settings.ARXIV_API_URL
        self.cache_dir = settings.CACHE_DIR
        os.makedirs(self.cache_dir, exist_ok=True)
        
    # [THÉORIE & JUSTIFICATION] : 
    # Le Rate Limiting est géré via un "Exponential Backoff".
    # Sur arXiv, les erreurs 503 (Service Unavailable) sont fréquentes sous charge réseau.
    # Au lieu d'échouer la pipeline d'ingestion (ce qui bloquerait NEXUS en production), 
    # l'appel va attendre 2s, puis 4s, puis 8s... jusqu'à 5 essais maximum.
    @retry(
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        retry=retry_if_exception_type((requests.exceptions.RequestException, ET.ParseError))
    )
    def fetch_papers(self, query: str = "", max_results: int = 10, start: int = 0) -> List[NexusDocument]:
        if not query:
            # Construction d'une requête ciblant explicitement l'IA et le ML
            cat_query = " OR ".join([f"cat:{c}" for c in settings.ARXIV_CATEGORIES])
            query = f"({cat_query})"
            
        params = {
            "search_query": query,
            "start": start,
            "max_results": max_results,
            "sortBy": "submittedDate",  # Assure le Temporal RAG plus tard (documents récents au top)
            "sortOrder": "descending"
        }
        
        logger.info(f"Appel arXiv API: {params}")
        response = requests.get(self.base_url, params=params, timeout=settings.REQUEST_TIMEOUT)
        response.raise_for_status()
        return self._parse_xml(response.text)
        
    def _parse_xml(self, xml_data: str) -> List[NexusDocument]:
        """
        [EXPLICATION] : L'API d'ArXiv retourne du XML (format Atom). On convertit ce XML
        en objets Pydantic structurés et unifiés.
        """
        root = ET.fromstring(xml_data)
        namespace = {'atom': 'http://www.w3.org/2005/Atom'}
        documents = []
        
        for entry in root.findall('atom:entry', namespace):
            try:
                doc_id = entry.find('atom:id', namespace).text
                title = entry.find('atom:title', namespace).text.replace('\n', ' ').strip()
                abstract = entry.find('atom:summary', namespace).text.replace('\n', ' ').strip()
                
                published = entry.find('atom:published', namespace).text
                published_date = datetime.strptime(published, "%Y-%m-%dT%H:%M:%SZ")
                
                authors = [a.find('atom:name', namespace).text for a in entry.findall('atom:author', namespace)]
                categories = [cat.attrib['term'] for cat in entry.findall('atom:category', namespace)]
                
                # Récupération de l'URL du PDF natif (stratégique pour le preprocessing Étape 2)
                pdf_url = ""
                for link in entry.findall('atom:link', namespace):
                    if link.attrib.get('title') == 'pdf':
                        pdf_url = link.attrib.get('href')
                        break
                if not pdf_url:
                    pdf_url = doc_id.replace('abs', 'pdf')
                
                doc = NexusDocument(
                    doc_id=doc_id,
                    source="arxiv",
                    title=title,
                    abstract=abstract,
                    content=abstract, 
                    authors=authors,
                    url=doc_id,
                    published_date=published_date,
                    categories=categories,
                    metadata={"pdf_url": pdf_url}
                )
                documents.append(doc)
            except Exception as e:
                logger.error(f"Erreur parsing arXiv : {e}")
                continue
        return documents

    def save_to_cache(self, documents: List[NexusDocument], filename: str):
        filepath = os.path.join(self.cache_dir, filename)
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump([doc.model_dump(mode='json') for doc in documents], f, ensure_ascii=False, indent=2)
        logger.info(f"{len(documents)} documents sauvegardés dans {filepath}")

if __name__ == "__main__":
    connector = ArxivConnector()
    print("Récupération des 5 derniers papiers en IA...")
    papers = connector.fetch_papers(max_results=5)
    
    for i, paper in enumerate(papers, 1):
        print(f"\n--- {paper.title} ---")
        print(f"Date: {paper.published_date} | Source: {paper.url}")
        
    if papers:
        connector.save_to_cache(papers, "arxiv_sample.json")
