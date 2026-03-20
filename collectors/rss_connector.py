import os
import json
import logging
import feedparser
from typing import List
from datetime import datetime
from time import mktime
from bs4 import BeautifulSoup

from collectors.arxiv_connector import NexusDocument
from config import settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# [THÉORIE & JUSTIFICATION] : 
# L'actualité tech est souvent diffusée gratuitement via les standards RSS ou Atom.
# Pas de Rate Limit bloquant global, ni d'API key.
# La bibliothèque `feedparser` standardise l'XML et gère les erreurs de format (bozo exception).
# Nous visons les médias majeurs pour le paramètre temporaire (Temporal RAG, Étape 6).
RSS_FEEDS = {
    "VentureBeat AI": "https://feeds.feedburner.com/venturebeat/SZYF",
    "Wired AI": "https://www.wired.com/feed/tag/ai/latest/rss",
    "MIT Tech Review": "https://www.technologyreview.com/feed/", # Couvre l'IA massivement
    "The Verge AI": "https://www.theverge.com/rss/artificial-intelligence/index.xml"
}

class RssConnector:
    """
    [EXPLICATION NEXUS] :
    Connecteur pour le scraping de flux RSS d'actualités technologiques.
    Critique pour ancrer la base de connaissances (Knowledge Base)
    dans le temps très présent (ex: "Quelle est l'actu sur Llama 3 aujourd'hui ?").
    """
    def __init__(self):
        self.cache_dir = settings.CACHE_DIR
        os.makedirs(self.cache_dir, exist_ok=True)
        
    def fetch_news(self, limit_per_feed: int = 5) -> List[NexusDocument]:
        """
        Récupère les derniers articles d'actualité IA via RSS.
        """
        documents = []
        for source_name, url in RSS_FEEDS.items():
            logger.info(f"Parsing du flux RSS: {source_name} ({url})")
            try:
                # Récupération HTTP gérée internalement par feedparser (supporte les Etag et 304 Not Modified)
                feed = feedparser.parse(url)
                
                # Validation de la robustesse réseau
                if feed.bozo:
                    logger.warning(f"Alerte format xml ou réseau sur {source_name}: {feed.bozo_exception}")
                    
                for entry in feed.entries[:limit_per_feed]:
                    doc = self._parse_entry(entry, source_name)
                    if doc:
                        documents.append(doc)
            except Exception as e:
                logger.error(f"Erreur lors du traitement du flux {source_name} : {e}")
                
        return documents
        
    def _parse_entry(self, entry: dict, source_name: str) -> NexusDocument:
        """
        Standardisation des articles de presse.
        """
        try:
            title = entry.get("title", "Article sans titre")
            doc_id = entry.get("id") or entry.get("link", "")
            if not doc_id:
                return None
                
            # [THÉORIE & JUSTIFICATION] : L'HTML brut plombe les Embeddings lexicaux et denses.
            # On utilise BeautifulSoup pour réduire l'article à son essence littérale.
            summary_html = entry.get("summary", "")
            soup = BeautifulSoup(summary_html, "html.parser")
            abstract = soup.get_text(separator=" ", strip=True)
            if not abstract:
                abstract = title
                
            content_html = ""
            if "content" in entry and len(entry.content) > 0:
                content_html = entry.content[0].value
            
            content_soup = BeautifulSoup(content_html, "html.parser")
            content = content_soup.get_text(separator=" ", strip=True) or abstract
            
            # Gestion des dates RSS/Atom - Vitale pour le RAG temporel.
            published_date = datetime.now()
            if "published_parsed" in entry and entry.published_parsed:
                published_date = datetime.fromtimestamp(mktime(entry.published_parsed))
            elif "updated_parsed" in entry and entry.updated_parsed:
                published_date = datetime.fromtimestamp(mktime(entry.updated_parsed))
                
            categories = []
            if "tags" in entry:
                categories = [tag.get("term", "") for tag in entry.tags if tag.get("term")]
                
            author = entry.get("author", source_name)
            authors = [author] if author else [source_name]
            
            doc = NexusDocument(
                # Hash robuste car les balises id RSS peuvent contenir des URL trop longues
                doc_id=f"news_{source_name.lower().replace(' ', '_')}_{hash(doc_id)}",
                source="rss_news",
                title=f"Actualité: {title}",
                abstract=abstract,
                content=content,
                authors=authors,
                url=entry.get("link", doc_id),
                published_date=published_date,
                categories=categories[:5],
                metadata={
                    "outlet": source_name,
                    "is_news": True
                }
            )
            return doc
        except Exception as e:
            logger.error(f"Erreur parsing article RSS: {e}")
            return None

    def save_to_cache(self, documents: List[NexusDocument], filename: str):
        filepath = os.path.join(self.cache_dir, filename)
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump([doc.model_dump(mode='json') for doc in documents], f, ensure_ascii=False, indent=2)
        logger.info(f"{len(documents)} articles sauvegardés dans {filepath}")

if __name__ == "__main__":
    connector = RssConnector()
    print("Récupération des toutes dernières actualités IA via RSS (2 articles par source)...")
    
    news = connector.fetch_news(limit_per_feed=2)
    
    for i, article in enumerate(news, 1):
        print(f"\n--- {article.title} ---")
        print(f"Source  : {article.metadata.get('outlet')} | Auteur : {article.authors[0]}")
        print(f"Date    : {article.published_date.strftime('%Y-%m-%d %H:%M')}")
        abstract_preview = (article.abstract[:200] + "...") if article.abstract else ""
        print(f"Bref    : {abstract_preview}")
        
    if news:
        connector.save_to_cache(news, "rss_sample.json")
        print(f"\nExtraction RSS réussie et sauvegardée localement.")
