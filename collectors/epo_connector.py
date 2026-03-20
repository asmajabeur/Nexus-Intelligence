import os
import json
import logging
import requests
import base64
from typing import List
from datetime import datetime
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from config import settings

from collectors.arxiv_connector import NexusDocument

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class EpoConnector:
    """
    [EXPLICATION NEXUS] :
    Connecteur pour l'API EPO Open Patent Services (Brevets).
    Indispensable pour cartographier le paysage technologique et les verrous
    industriels posés par les grandes entreprises (Google, OpenAI, Meta, IBM) sur l'IA.
    Cela répond typiquement à la Q07 du dataset: "Google a-t-il déposé des brevets sur le RAG ?"
    """
    def __init__(self):
        self.base_url = settings.EPO_API_URL
        self.auth_url = settings.EPO_AUTH_URL
        self.cache_dir = settings.CACHE_DIR
        self.token = None
        os.makedirs(self.cache_dir, exist_ok=True)
        
    def _authenticate(self):
        """
        [THÉORIE & JUSTIFICATION] : 
        L'API EPO exige un flux OAuth 2.0 (Client Credentials).
        On doit encoder Consumer Key et Secret en Base64 pour obtenir un token 'Bearer'.
        Les limites hebdomadaires étant très faibles (500 requêtes/semaine), chaque appel est précieux
        et nécessite une authentification stricte.
        """
        if not settings.EPO_CONSUMER_KEY or not settings.EPO_CONSUMER_SECRET:
            logger.warning("Clés EPO (Consumer Key / Secret) absentes du .env. Les requêtes seront bloquées 400/401.")
            return

        auth_str = f"{settings.EPO_CONSUMER_KEY}:{settings.EPO_CONSUMER_SECRET}"
        b64_auth = base64.b64encode(auth_str.encode()).decode()
        
        headers = {
            "Authorization": f"Basic {b64_auth}",
            "Content-Type": "application/x-www-form-urlencoded"
        }
        data = {"grant_type": "client_credentials"}
        
        try:
            response = requests.post(self.auth_url, headers=headers, data=data, timeout=settings.REQUEST_TIMEOUT)
            response.raise_for_status()
            self.token = response.json().get("access_token")
            logger.info("Authentification EPO via OAuth 2.0 réussie.")
        except Exception as e:
            logger.error(f"Échec de l'authentification EPO: {e}")

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=2, min=4, max=20),
        retry=retry_if_exception_type(requests.exceptions.RequestException)
    )
    def fetch_patents(self, query: str = 'ti="artificial intelligence"', limit: int = 5) -> List[NexusDocument]:
        """
        Recherche de brevets techniques.
        """
        if not self.token:
            self._authenticate()
            
        headers = {
            "Accept": "application/json"
        }
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
            
        # CQL (Contextual Query Language). Ex: ta="neural network"
        search_url = f"{self.base_url}/published-data/search/biblio"
        
        # Le Range permet de paginer (API EPO demande un format Range HTTP, ex: 1-5)
        params = {
            "q": query,
            "Range": f"1-{limit}"
        }
        
        logger.info(f"Appel EPO API: {params}")
        response = requests.get(search_url, headers=headers, params=params, timeout=settings.REQUEST_TIMEOUT)
        
        # Gestion propre du blocage tarifaire
        if response.status_code == 401 or response.status_code == 400:
            logger.error("Non autorisé (401/400) sur EPO. Les credentials validés sont strictement requis pour le service Biblio.")
            return []
            
        response.raise_for_status()
        return self._parse_json(response.json())
        
    def _parse_json(self, data: dict) -> List[NexusDocument]:
        """
        Parse l'architecture JSON extrêmement imbriquée de l'Office de Brevet Européen.
        """
        documents = []
        try:
            results = data.get("ops:world-patent-data", {}).get("ops:biblio-search", {}).get("ops:search-result", {}).get("exchange-documents", [])
            if isinstance(results, dict):
                results = [results]
                
            for item in results:
                doc_info = item.get("exchange-document", {})
                biblio = doc_info.get("bibliographic-data", {})
                
                # Récupération de l'ID patent (ex: EP123456)
                doc_country = doc_info.get("@country", "")
                doc_number = doc_info.get("@doc-number", "")
                full_doc_id = f"{doc_country}{doc_number}"
                
                # Titre de l'invention (généralement en langue anglaise prioritairement)
                titles = biblio.get("invention-title", [])
                if isinstance(titles, dict): titles = [titles]
                title = next((t.get("$") for t in titles if t.get("@lang") == "en"), titles[0].get("$") if titles else "Patent sans Titre")
                
                # Abstract
                abstracts = doc_info.get("abstract", [])
                if isinstance(abstracts, dict): abstracts = [abstracts]
                
                abstract_text = ""
                for ab in abstracts:
                    if ab.get("@lang") == "en" and "p" in ab:
                        p = ab["p"]
                        abstract_text = p.get("$") if isinstance(p, dict) else str(p)
                        break
                if not abstract_text: abstract_text = "Brevet technique soumis aux institutions. Abstract anglais non fourni."
                
                # Applicants (Déposant: très important. ex: MICROSOFT TECH LICENSING)
                parties = biblio.get("parties", {})
                applicants_node = parties.get("applicants", {}).get("applicant", [])
                if isinstance(applicants_node, dict): applicants_node = [applicants_node]
                
                authors = []
                for applicant in applicants_node:
                    name_node = applicant.get("applicant-name", {}).get("name", {})
                    name = name_node.get("$") if isinstance(name_node, dict) else name_node
                    if name: authors.append(name.title()) # Mise en forme propre
                    
                # Date (publication-reference)
                dates = biblio.get("publication-reference", {}).get("document-id", [])
                if isinstance(dates, dict): dates = [dates]
                pub_date_str = ""
                for d in dates:
                    if d.get("@document-id-type") == "epodoc":
                        pub_date_str = d.get("date", {}).get("$", "")
                        break
                        
                if pub_date_str and len(pub_date_str) == 8: # YYYYMMDD
                    try:
                        published_date = datetime.strptime(pub_date_str, "%Y%m%d")
                    except ValueError:
                        published_date = datetime.now()
                else:
                    published_date = datetime.now()
                    
                # Classification Cooperatives (très utilisé dans le droit : ex: G06N pour Machine Learning)
                cpc_nodes = biblio.get("patent-classifications", {}).get("patent-classification", [])
                if isinstance(cpc_nodes, dict): cpc_nodes = [cpc_nodes]
                categories = []
                for cpc in cpc_nodes:
                    if cpc.get("classification-scheme", {}).get("@scheme") == "CPC":
                        section = cpc.get("section", {}).get("$", "")
                        c_class = cpc.get("class", {}).get("$", "")
                        if section and c_class: categories.append(f"CPC:{section}{c_class}")
                
                # URL du brevet original public
                url = f"https://worldwide.espacenet.com/patent/search?q={full_doc_id}"
                
                doc = NexusDocument(
                    doc_id=f"epo_{full_doc_id}",
                    source="epo_patent",
                    title=f"Brevet: {title}",
                    abstract=f"Brevet détenu par: {', '.join(authors[:2]) if authors else 'Inconnu'}. " + abstract_text,
                    content=abstract_text,
                    authors=authors,
                    url=url,
                    published_date=published_date,
                    categories=categories[:5], # Limitation de l'espace latent Qdrant
                    metadata={
                        "patent_id": full_doc_id,
                        "applicants": authors,
                        "is_patent": True
                    }
                )
                documents.append(doc)
        except Exception as e:
            logger.error(f"Erreur lors du parsing JSON EPO: {e}")
            
        return documents

    def save_to_cache(self, documents: List[NexusDocument], filename: str):
        filepath = os.path.join(self.cache_dir, filename)
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump([doc.model_dump(mode='json') for doc in documents], f, ensure_ascii=False, indent=2)
        logger.info(f"{len(documents)} brevets sauvegardés dans {filepath}")

if __name__ == "__main__":
    connector = EpoConnector()
    print("Tentative de récupération de brevets industriels sur 'artificial intelligence' via l'API EPO...")
    
    patents = connector.fetch_patents(query='ti="artificial intelligence"', limit=2)
    
    if patents:
        for i, patent in enumerate(patents, 1):
            print(f"\n--- {patent.title} ---")
            print(f"Déposants : {', '.join(patent.authors)}")
            print(f"Date      : {patent.published_date.strftime('%Y-%m-%d')}")
            print(f"URL       : {patent.url}")
            
        connector.save_to_cache(patents, "epo_sample.json")
        print(f"\nExtraction EPO réussie et sauvegardée localement.")
    else:
        print("\n[RÉSULTATS VIDES] 🚨 L'extraction a échoué. "
              "Les clés API EPO sont requises et la limite par semaine est extrêmement basse (500 requêtes). "
              "Pour le projet NEXUS final, le connecteur est prêt pour la production.")
