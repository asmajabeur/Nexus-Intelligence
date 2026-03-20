import os
import logging
from typing import List, Dict, Any
from pydantic import BaseModel
from langchain_text_splitters import RecursiveCharacterTextSplitter

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from processors.document_processor import ProcessedDocument

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class NexusChunk(BaseModel):
    """
    Format final d'un fragment de document.
    Il est prêt à être encodé en vecteur (Étape 4) puis stocké dans Qdrant (Étape 5).
    """
    chunk_id: str
    doc_id: str
    text: str
    metadata: Dict[str, Any]

class MultiStrategyChunker:
    """
    [EXPLICATION NEXUS] :
    Ce module fragmente les textes massifs académiques en blocs sémantiques digestes.
    Il applique une approche "Section-Aware", c'est-à-dire qu'il chunk *section par section*
    pour éviter qu'une phrase de l'Introduction ne soit fusionnée avec une conclusion,
    ce qui détruirait l'attention du LLM lors de la génération.
    """
    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 50):
        # [THÉORIE & JUSTIFICATION] : 
        # On utilise RecursiveCharacterTextSplitter combiné à `from_tiktoken_encoder`.
        # Pourquoi ? Parce qu'un modèle d'Embedding compte en TOKENS, pas en caractères.
        # Couper à 500 tokens permet de maximiser la fenêtre d'entrée de 'multilingual-e5-large'
        # sans risque de troncature silencieuse par le modèle (qui ruinerait la récupération).
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
        self.text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
            model_name="gpt-4", # cl100k_base (standard BPE tokenizer très performant)
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            # Séparateurs par ordre de priorité sémantique :
            separators=["\n\n", "\n", ".", "?", "!", " ", ""]
        )
        
    def chunk_document(self, processed_doc: ProcessedDocument) -> List[NexusChunk]:
        """Découpe un document en préservant son héritage via l'injection de métadonnées."""
        chunks = []
        
        # [THÉORIE & JUSTIFICATION] : 
        # C'est la pierre angulaire du RAG d'entreprise : la Propagation Métadonnée.
        # CHAQUE chunk doit posséder TOUT le contexte de son parent. Sans ça, un chunk 
        # contenant juste "Nous avons répliqué l'expérience" n'aurait aucune valeur car 
        # le LLM ne saurait ni *qui* parle, ni de *quelle* source, ni *quand*.
        base_metadata = {
            "doc_id": processed_doc.doc_id,
            "source": processed_doc.original_doc.source,
            "title": processed_doc.original_doc.title,
            "published_date": processed_doc.original_doc.published_date.isoformat(),
            "authors": processed_doc.original_doc.authors,
            "categories": processed_doc.original_doc.categories,
            "quality_score": processed_doc.quality_score,
            "entities_models": processed_doc.entities.get("models", []),
            "entities_datasets": processed_doc.entities.get("datasets", []),
        }

        # Approche 1 : Section-Aware Chunking (si sections détectées à l'Étape 2)
        if processed_doc.sections and len(processed_doc.sections) > 1:
            for section_name, section_text in processed_doc.sections.items():
                if not section_text.strip():
                    continue
                    
                section_chunks = self.text_splitter.split_text(section_text)
                
                for i, text_chunk in enumerate(section_chunks):
                    # Clonage profond des métadonnées
                    chunk_meta = base_metadata.copy()
                    chunk_meta["section"] = section_name
                    chunk_meta["chunk_index"] = i
                    chunk_meta["chunking_strategy"] = "section_aware"
                    
                    # Qdrant exige une UUID mais un hash reproductible ou un ID textuel fort
                    # est vital pour écraser (upsert) les doublons lors des pipelines futurs.
                    chunk_id = f"{processed_doc.doc_id}_{section_name}_chk{i}"
                    
                    chunks.append(NexusChunk(
                        chunk_id=chunk_id,
                        doc_id=processed_doc.doc_id,
                        text=text_chunk,
                        metadata=chunk_meta
                    ))
        else:
            # Approche 2 : Standard Chunking (Fallback: RSS News, Papiers courts sans structure)
            standard_chunks = self.text_splitter.split_text(processed_doc.clean_text)
            for i, text_chunk in enumerate(standard_chunks):
                chunk_meta = base_metadata.copy()
                chunk_meta["section"] = "Full_Text"
                chunk_meta["chunk_index"] = i
                chunk_meta["chunking_strategy"] = "standard_recursive"
                
                chunk_id = f"{processed_doc.doc_id}_full_chk{i}"
                
                chunks.append(NexusChunk(
                    chunk_id=chunk_id,
                    doc_id=processed_doc.doc_id,
                    text=text_chunk,
                    metadata=chunk_meta
                ))
                
        return chunks

if __name__ == "__main__":
    from datetime import datetime
    from collectors.arxiv_connector import NexusDocument
    from processors.document_processor import DocumentProcessor
    
    # 1. On recrée artificiellement le pipeline de l'Etape 2
    doc_mock = NexusDocument(
        doc_id="arxiv_2401.99999",
        source="arxiv",
        title="Scaling Laws for LLaMA on GSM8K",
        abstract="We test math reasoning scaling.",
        content="Abstract\nWe aim to test math reasoning on GSM8K using LLaMA.\n\n" + 
                "1. Introduction\n" + "With GPT-4 being closed, assessing open source LLMs like Mixtral on MMLU and GSM8K is important. " * 30 + "\n\n" +
                "3. Results\nWe achieve 89% Accuracy and outstanding Perplexity compared to baseline LLaMA. " * 20 + "\n\n" +
                "4. Conclusion\nOpen models bridge the gap.",
        authors=["Alice", "Bob"],
        url="http://arxiv.org/abs/2401.99999",
        published_date=datetime.now(),
        categories=["cs.AI"],
        metadata={}
    )
    
    processor = DocumentProcessor()
    processed = processor.process(doc_mock) # Extraction des sections et du NER via l'Étape 2
    
    # 2. On exécute l'Étape 3
    print("\n" + "="*50)
    print("--- RÉSULTAT DU CHUNKING MULTI-STRATÉGIE (ÉTAPE 3) ---")
    print("="*50)
    
    # On force un tout petit chunk_size (100 tokens) pour démontrer physiquement la coupure
    chunker = MultiStrategyChunker(chunk_size=100, chunk_overlap=10) 
    chunks = chunker.chunk_document(processed)
    
    print(f"\nDocument d'origine (ID) : {processed.doc_id}")
    print(f"Nombre total de chunks générés (Taille ciblée : 100 tokens max) : {len(chunks)}\n")
    
    for c in chunks[:4]: # Afficher les 4 premiers pour ne pas polluer le log
        print(f"[CHUNK ID] : {c.chunk_id}")
        print(f"[SECTION]  : {c.metadata.get('section')}")
        print(f"[STRATÉGIE]: {c.metadata.get('chunking_strategy')}")
        print(f"[ENTITÉS]  : Modèles={c.metadata.get('entities_models')} | Datasets={c.metadata.get('entities_datasets')}")
        print(f"[TEXTE]    : {c.text[:120]}...\n")
