import os
import json
import logging
import requests
from typing import List
from datetime import datetime
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from config import settings

# Importation du schéma partagé depuis arxiv_connector.
# On veillera à abstraire cela dans un payload plus "propre" au besoin (ex: core/models.py).
from collectors.arxiv_connector import NexusDocument

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class HuggingFaceConnector:
    """
    [EXPLICATION NEXUS] : 
    Connecteur pour l'API HuggingFace (Modèles).
    Sert à extraire le statut des modèles Open Source, leurs performances
    (likes, téléchargements), et leurs use-cases (pipeline_tag) pour intégrer 
    l'écosystème open-source aux réponses de NEXUS.
    """
    def __init__(self):
        self.base_url = settings.HF_API_URL
        self.cache_dir = settings.CACHE_DIR
        self.headers = {}
        
        # [THÉORIE & JUSTIFICATION] : L'API permet les calls en Read-Only sans token,
        # mais on insère le header Bearer si le token est dans le fichier .env
        # Cela augmente considérablement les quotas HTTP si le scraper monte en charge.
        if settings.HF_TOKEN:
            self.headers["Authorization"] = f"Bearer {settings.HF_TOKEN}"
            
        os.makedirs(self.cache_dir, exist_ok=True)
        
    # [THÉORIE & JUSTIFICATION] : On persiste sur les règles de production: Backoff Exponentiel.
    @retry(
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        retry=retry_if_exception_type(requests.exceptions.RequestException)
    )
    def fetch_models(self, query: str = "LLM", limit: int = 10) -> List[NexusDocument]:
        """
        Récupère les modèles depuis le Hub HF en fonction d'un mot-clé.
        """
        params = {
            "search": query,
            "limit": limit,
            "sort": "downloads",  # On priorise toujours les modèles qui font autorité
            "direction": -1,
            "full": "true"        # Demande complète pour récolter 'createdAt', 'likes', 'tags', etc.
        }
        
        logger.info(f"Appel HuggingFace API: {params}")
        response = requests.get(self.base_url, headers=self.headers, params=params, timeout=settings.REQUEST_TIMEOUT)
        response.raise_for_status()
        
        models_data = response.json()
        return self._parse_json(models_data)
        
    def _parse_json(self, models_data: List[dict]) -> List[NexusDocument]:
        """
        Mappe la structure JSON HuggingFace complexe dans notre objet universel NexusDocument.
        """
        documents = []
        for item in models_data:
            try:
                model_id = item.get("id", "Unknown")
                
                pipeline_tag = item.get("pipeline_tag", "unknown")
                tags = item.get("tags", [])
                likes = item.get("likes", 0)
                downloads = item.get("downloads", 0)
                
                # Construction d'un Abstract artificiel mais contextuellement très fort
                # Ce chunk aidera grandement pour les requêtes type : "Quel modèle bat GPT-4 ?"
                abstract = (f"Modèle HuggingFace: {model_id}. "
                            f"Tâche principale: {pipeline_tag}. "
                            f"Cette ressource possède {downloads} téléchargements et {likes} likes "
                            f"sur le tag {tags[0] if tags else 'général'}.")
                
                # Traitement des Dates : l'API HF est moins stricte que ArXiv sur les dates de publication.
                date_str = item.get("lastModified") or item.get("createdAt")
                if date_str:
                    try:
                        # Format attendu : "2024-03-01T10:00:00.000Z"
                        published_date = datetime.strptime(date_str.split(".")[0], "%Y-%m-%dT%H:%M:%S")
                    except ValueError:
                        published_date = datetime.now()
                else:
                    published_date = datetime.now()
                    
                # Gestion des auteurs (ex: meta-llama/Llama-2-7b -> auteur = meta-llama)
                authors = [item.get("author")] if item.get("author") else []
                if not authors and "/" in model_id:
                    authors = [model_id.split("/")[0]]

                # Extraction du Model Card (Readme) via une stratégie simple si présent dans 'cardData' ou 'siblings'
                # Pour l'étape 1, le titre/abstract combiné suffira dans `content`.
                doc = NexusDocument(
                    doc_id=f"hf_model_{model_id.replace('/', '_')}",
                    source="huggingface",
                    title=f"Modèle IA: {model_id}",
                    abstract=abstract,
                    content=abstract,
                    authors=authors,
                    url=f"https://huggingface.co/{model_id}",
                    published_date=published_date,
                    categories=tags[:5], # Limitation stricte des vectorités
                    metadata={
                        "likes": likes,
                        "downloads": downloads,
                        "pipeline_tag": pipeline_tag,
                        "model_id_raw": model_id
                    }
                )
                documents.append(doc)
            except Exception as e:
                logger.error(f"Erreur parsing modèle HF {item.get('id')}: {e}")
                
        return documents

    def save_to_cache(self, documents: List[NexusDocument], filename: str):
        filepath = os.path.join(self.cache_dir, filename)
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump([doc.model_dump(mode='json') for doc in documents], f, ensure_ascii=False, indent=2)
        logger.info(f"{len(documents)} documents sauvegardés dans {filepath}")

if __name__ == "__main__":
    connector = HuggingFaceConnector()
    print("Récupération de 5 modèles HF populaires sur le terme 'LLM'...")
    models = connector.fetch_models(query="LLM", limit=5)
    
    for i, model in enumerate(models, 1):
        print(f"\n--- Modèle {i} ---")
        print(f"Titre  : {model.title}")
        print(f"URL    : {model.url}")
        print(f"Auteur : {model.authors[0] if model.authors else 'N/A'}")
        print(f"Tags   : {', '.join(model.categories)}")
        
    if models:
        connector.save_to_cache(models, "hf_sample.json")
        print(f"\nExtraction HF réussie et sauvegardée localement.")
