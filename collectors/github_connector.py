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

class GithubConnector:
    """
    [EXPLICATION NEXUS] : 
    Connecteur pour l'API GitHub Search.
    Permet de récupérer les dépôts open-source d'IA avec leurs métriques (Stars, Forks, Topics)
    pour répondre aux questions orientées code ou ingénierie de la littérature (ex: "Quel repo a le plus de stars pour fine-tuner un LLM ?").
    """
    def __init__(self):
        self.base_url = settings.GITHUB_API_URL
        self.cache_dir = settings.CACHE_DIR
        self.headers = {
            "Accept": "application/vnd.github.v3+json"
        }
        
        # [THÉORIE & JUSTIFICATION] : 
        # L'API GitHub non authentifiée est rudement limitée à 60 requêtes/heure. 
        # Avec un Token, elle passe à 5000 requêtes/heure, ce qui est obligatoire pour 
        # configurer un pipeline d'ingestion quotidienne Airflow (via le header Authorization: Bearer ou token).
        if settings.GITHUB_TOKEN:
            self.headers["Authorization"] = f"token {settings.GITHUB_TOKEN}"
            
        os.makedirs(self.cache_dir, exist_ok=True)
        
    @retry(
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        retry=retry_if_exception_type(requests.exceptions.RequestException)
    )
    def fetch_repos(self, query: str = "topic:artificial-intelligence", limit: int = 10) -> List[NexusDocument]:
        """
        Recherche des dépôts GitHub selon un standard Q/A d'engouement technique.
        """
        search_url = f"{self.base_url}/search/repositories"
        
        params = {
            "q": query,
            "sort": "stars",
            "order": "desc",
            "per_page": limit
        }
        
        logger.info(f"Appel GitHub API (Search): {params}")
        response = requests.get(search_url, headers=self.headers, params=params, timeout=settings.REQUEST_TIMEOUT)
        
        # Résilience explicite face au Rate Limiting HTTP 403 propre à GitHub
        if response.status_code == 403 and 'X-RateLimit-Remaining' in response.headers and response.headers['X-RateLimit-Remaining'] == '0':
             logger.warning("HTTP 403: Rate limit GitHub dépassé.")
             
        response.raise_for_status()
        
        data = response.json()
        return self._parse_json(data.get("items", []))
        
    def _parse_json(self, repos_data: List[dict]) -> List[NexusDocument]:
        documents = []
        for item in repos_data:
            try:
                full_name = item.get("full_name", "")
                description = item.get("description") or "Description non disponible."
                
                # Ces métadonnées sont cruciales pour le Retrieval Vectoriel (on map Stars sur une pertinence via Embeddings + Dense Rank)
                stars = item.get("stargazers_count", 0)
                language = item.get("language", "Non spécifié")
                topics = item.get("topics", [])
                
                # Abstract factuel, extrêmement utile pour un encodeur type e5
                abstract = (f"Dépôt GitHub: {full_name}. Langage principal: {language}. "
                            f"Ce projet Open Source spécialisé compte {stars} étoiles. "
                            f"Description: {description}")
                
                # Date de dernière poussée de code (pushed_at) car l'IA évolue vite.
                updated_at_str = item.get("pushed_at") or item.get("updated_at")
                if updated_at_str:
                    try:
                        published_date = datetime.strptime(updated_at_str, "%Y-%m-%dT%H:%M:%SZ")
                    except ValueError:
                        published_date = datetime.now()
                else:
                    published_date = datetime.now()
                
                owner = item.get("owner", {}).get("login", "")
                authors = [owner] if owner else []
                
                url = item.get("html_url", "")
                
                doc = NexusDocument(
                    doc_id=f"github_repo_{full_name.replace('/', '_')}",
                    source="github",
                    title=f"Open Source Repo: {full_name}",
                    abstract=abstract,
                    content=description, 
                    authors=authors,
                    url=url,
                    published_date=published_date,
                    categories=topics[:5],
                    metadata={
                        "stargazers_count": stars,
                        "language": language,
                        "repo_name": full_name,
                        "topics": topics
                    }
                )
                documents.append(doc)
            except Exception as e:
                logger.error(f"Erreur parsing document GitHub {item.get('full_name')}: {e}")
                
        return documents

    def save_to_cache(self, documents: List[NexusDocument], filename: str):
        filepath = os.path.join(self.cache_dir, filename)
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump([doc.model_dump(mode='json') for doc in documents], f, ensure_ascii=False, indent=2)
        logger.info(f"{len(documents)} documents sauvegardés dans {filepath}")

if __name__ == "__main__":
    connector = GithubConnector()
    print("Récupération du top 5 des repos contenant 'LLM' dans leur topic...")
    repos = connector.fetch_repos(query="topic:llm", limit=5)
    
    for i, repo in enumerate(repos, 1):
        print(f"\n--- Titre : {repo.title} ---")
        print(f"Stars : {repo.metadata.get('stargazers_count')} 🌟")
        desc_preview = (repo.content[:150] + "...") if repo.content else ""
        print(f"Desc  : {desc_preview}")
        print(f"Topics: {', '.join(repo.categories)}")
        
    if repos:
        connector.save_to_cache(repos, "github_sample.json")
        print(f"\nExtraction GitHub réussie et sauvegardée localement.")
