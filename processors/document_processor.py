import os
import re
import logging
import requests
import fitz  # PyMuPDF
from pylatexenc.latex2text import LatexNodes2Text
from typing import Dict, Any, List
from datetime import datetime
from pydantic import BaseModel

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from collectors.arxiv_connector import NexusDocument

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ProcessedDocument(BaseModel):
    """
    [EXPLICATION NEXUS] :
    Document enrichi après le pre-processing.
    Prêt pour le Chunking Multi-Stratégie (Etape 3).
    """
    doc_id: str
    original_doc: NexusDocument
    clean_text: str
    sections: Dict[str, str]
    entities: Dict[str, List[str]]
    quality_score: float

class DocumentProcessor:
    """
    [EXPLICATION NEXUS] :
    Ce processeur agit comme un ETL (Extract, Transform, Load) au niveau sémantique.
    Il transforme les PDFs illisibles et le HTML en texte propre, détecte la structure
    académique, nettoie les équations LaTeX (qui ruinent les scores de similarité cosinus)
    et extrait les entités (NER) pour le metadata filtering dans Qdrant (Étape 5).
    """
    def __init__(self):
        # [THÉORIE & JUSTIFICATION] :
        # Le LaTeX brut (ex: $\frac{1}{n}$) dégrade massivement la perception d'un LLM lors du RAG.
        # pylatexenc traduit ça récursivement en unicode ou ASCII lisible (ex: 1/n).
        self.latex_cleaner = LatexNodes2Text()
        
        # Dictionnaires heuristiques pour l'extraction d'entités (simili-NER déterministe)
        # Évite le chargement coûteux en RAM d'un modèle Spacy lg complet et garantit une latence < 4s cible.
        self.known_models = [r"GPT-[34o]+", r"LLaMA(?:-?\d(?:[.\d]+)?[A-Z]*)?", r"Mistral(?:-?\d?[A-Z]*\b)?", r"Mixtral", r"Claude(?:-?\d(?:[.\d]+)?)?", r"BERT", r"RoBERTa", r"T5", r"Gemini(?:-?\d(?:[.\d]+)?)?"]
        self.known_datasets = [r"MMLU", r"HumanEval", r"GSM8K", r"TruthfulQA", r"SQuAD", r"WMT\d+", r"ImageNet"]
        self.known_metrics = [r"BLEU", r"ROUGE(?:-[12L])?", r"Perplexity", r"F1-score", r"Accuracy", r"Hit@\d+", r"MRR"]

    def process(self, doc: NexusDocument) -> ProcessedDocument:
        """Pipeline principal de pre-processing appliqué au NexusDocument consituté à l'Etape 1."""
        logger.info(f"Processing document: {doc.doc_id} de la source {doc.source}")
        
        raw_text = doc.content
        
        # 1. Pipeline spécifique PDF (ex: ArXiv)
        if doc.source == "arxiv" and getattr(doc, "metadata", {}).get("pdf_url"):
            pdf_text = self._extract_text_from_pdf(doc.metadata["pdf_url"])
            if pdf_text:
                raw_text = pdf_text
                
        # 2. Nettoyage du LaTeX (très lourd dans les papers et le markdown HF)
        clean_text = self._clean_latex(raw_text)
        
        # 3. Structuration en sections
        sections = self._detect_sections(clean_text)
        
        # 4. Extraction d'entités (NER)
        entities = self._extract_entities(clean_text)
        
        # 5. Calcul de la qualite pre-chunking
        score = self._calculate_quality_score(clean_text, sections, entities)
        
        return ProcessedDocument(
            doc_id=doc.doc_id,
            original_doc=doc,
            clean_text=clean_text,
            sections=sections,
            entities=entities,
            quality_score=score
        )

    def _extract_text_from_pdf(self, pdf_url: str) -> str:
        """
        [THÉORIE & JUSTIFICATION] : 
        L'utilisation de PyMuPDF (fitz) a été choisie plutôt que pdfminer
        car c'est un wrapper C++ ultra-rapide et tolérant aux erreurs, 
        critère impératif pour une boucle d'ingestion asynchrone type Airflow.
        """
        try:
            logger.info(f"Téléchargement du PDF ArXiv en RAM : {pdf_url}")
            # Remplacement d'URL vers la version PDF brute si nécessaire
            pdf_url = pdf_url.replace("abs", "pdf")
            response = requests.get(pdf_url, timeout=40)
            response.raise_for_status()
            
            # Lecture du flux binaire (zéro I/O disque lent)
            doc_fitz = fitz.open(stream=response.content, filetype="pdf")
            text = ""
            for page in doc_fitz:
                text += page.get_text() + "\n"
                
            return text
        except Exception as e:
            logger.warning(f"Echec extraction PDF {pdf_url}: {e}. Fallback vers l'abstract initial.")
            return ""

    def _clean_latex(self, text: str) -> str:
        """Remplace le formatage mathématique par du texte."""
        try:
            # Nettoyage ultra basique avant passage au parser qui peut planter sur du mauvais markup
            text = text.replace(r"\n", "\n")
            
            # Le LatexNodes2Text peut être lent sur de très gros documents. 
            # On le garde simple pour ce projet (timeout interne non supporté directement).
            cleaned = self.latex_cleaner.latex_to_text(text)
            return cleaned
        except Exception as e:
            logger.warning(f"Erreur du parser LaTeX (pylatexenc), conservation du texte d'origine. Err: {e}")
            return text

    def _detect_sections(self, text: str) -> Dict[str, str]:
        """
        [THÉORIE & JUSTIFICATION] :
        Découpe un texte académique standard (Abstract, Intro, Methods, Results, Conclusion).
        Vise à préparer l'Étape 3 : "Section-aware chunking", où une question sur 
        "Quels sont les résultats ?" sera directement alignée (dense) sur le VectorSpace des "Results".
        """
        sections = {}
        patterns = {
            "Abstract": r"(?i)(?:Abstract|ABSTRACT)\n+(.*?)(?=\n(?:1\.?\s*)?(?:Introduction|INTRODUCTION)|$)",
            "Introduction": r"(?i)(?:1\.?\s*)?(?:Introduction|INTRODUCTION)\n+(.*?)(?=\n(?:2\.?\s*)[A-Z]|$)",
            "Methods": r"(?i)\n(?:2\.?\s*|3\.?\s*)?(?:Methods|Methodology|Proposed Method|Approach)\n+(.*?)(?=\n(?:\d\.?\s*)[A-Z]|$)",
            "Results": r"(?i)\n(?:3\.?\s*|4\.?\s*|5\.?\s*)?(?:Results|Experiments|Evaluation|Discussion)\n+(.*?)(?=\n(?:\d\.?\s*)[A-Z]|$)",
            "Conclusion": r"(?i)\n(?:\d\.?\s*)?(?:Conclusion|Conclusions)\n+(.*?)(?=\n(?:References|Acknowledgments|Appendix)|$)",
        }
        
        for sec_name, pattern in patterns.items():
            match = re.search(pattern, text, re.DOTALL)
            if match:
                sections[sec_name] = match.group(1).strip()
                
        # Fallback pour le contenu principal si les sections précises ne matchent pas (cas des News ou HF)
        if not sections:
            sections["Full_Text"] = text.strip()
            
        return sections

    def _extract_entities(self, text: str) -> Dict[str, List[str]]:
        """Extraction NER à base de Regex ciblées."""
        entities = {"models": [], "datasets": [], "metrics": []}
        
        for pattern in self.known_models:
            # On utilise set() pour dédoublonner
            matches = set(re.findall(f"\\b{pattern}\\b", text, re.IGNORECASE))
            entities["models"].extend(list(matches))
            
        for pattern in self.known_datasets:
            matches = set(re.findall(f"\\b{pattern}\\b", text, re.IGNORECASE))
            entities["datasets"].extend(list(matches))
            
        for pattern in self.known_metrics:
            matches = set(re.findall(f"\\b{pattern}\\b", text, re.IGNORECASE))
            entities["metrics"].extend(list(matches))
            
        # Dé-duplication finale et standardisation (Upper case)
        return {k: list(set(v)) for k, v in entities.items()}

    def _calculate_quality_score(self, text: str, sections: Dict[str, str], entities: Dict[str, List[str]]) -> float:
        """
        Score arbitraire RAG.
        Doc très court = 0.
        Doc avec de la méthode + des modèles cités = Score élevé.
        """
        score = 0.0
        
        length = len(text)
        if length > 500: score += 0.2
        if length > 3000: score += 0.2
        if length > 10000: score += 0.1
        
        # Un document bien formaté (Abstract + Intro) a fondamentalement plus de valeur académique
        if "Abstract" in sections or "Introduction" in sections: score += 0.2
        if "Results" in sections or "Methods" in sections: score += 0.1
        
        # Le NER révèle la "densité" technique
        total_entities = sum(len(e) for e in entities.values())
        if total_entities > 0: score += 0.1
        if total_entities >= 3: score += 0.1
        
        return min(round(score, 2), 1.0)


if __name__ == "__main__":
    import json
    processor = DocumentProcessor()
    
    # ---------------------------------------------------------
    # TEST AVEC DONNEE FACTICE - Rendu structuré dans le shell
    # ---------------------------------------------------------
    doc_mock = NexusDocument(
        doc_id="arxiv_2401.12345",
        source="arxiv",
        title="Scaling Laws for LLaMA on GSM8K",
        abstract="We test math reasoning scaling.",
        content="""Abstract
We aim to test math reasoning on GSM8K using LLaMA.
1. Introduction
With GPT-4 being closed, assessing open source LLMs like Mixtral on MMLU and GSM8K is important. We optimize the formula: $E = mc^2 + \sum_{i} x_i$.
3. Results
We achieve 89% Accuracy and outstanding Perplexity compared to baseline LLaMA.
4. Conclusion
Open models bridge the gap.""",
        authors=["John Doe"],
        url="http://arxiv.org/abs/2401.12345",
        published_date=datetime.now(),
        categories=["cs.AI"]
    )
    
    # Simuler le manque de PDF pour déclencher la Regex / LaTeX classique en local
    processed = processor.process(doc_mock)
    print("\n\n" + "="*50)
    print("--- RÉSULTAT DU PIPELINE DE PREPROCESSING (ÉTAPE 2) ---")
    print("="*50)
    print(f"ID Document    :: {processed.doc_id}")
    print(f"Score qualité  :: {processed.quality_score} / 1.0")
    print(f"Entités NER    :: {json.dumps(processed.entities, indent=2)}")
    print(f"Sections Détec.:: {list(processed.sections.keys())}")
    
    # Affichage de l'exemple du nettoyage LaTeX
    print("\n--- Extrait LaTeX Nettoyé (Introduction) ---")
    print(processed.sections.get("Introduction", "N/A"))
