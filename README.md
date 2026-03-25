---
title: Nexus Intelligence
emoji: 🌌
colorFrom: blue
colorTo: purple
sdk: docker
pinned: false
---
# NEXUS AI — Moteur de Veille Stratégique RAG Multi-Agent

NEXUS est une plateforme d'Intelligence Artificielle de classe entreprise conçue pour agréger, sourcer, analyser et synthétiser l'état de l'art scientifique et technologique mondial. 
Elle résout spécifiquement les problèmes d'hallucination des LLMs grâce à une architecture **GraphRAG Temporelle**.

## 🚀 Architecture Globale (Pipeline MLOps)

Le système est découpé en 10 étapes modulaires constituant le pipeline ETL et RAG :

1. **Collecteurs de Données** (`collectors/`) : Ingère via API (ArXiv, GitHub, HuggingFace, SemanticScholar, EPO Brevets, RSS).
2. **Preprocessing Scientifique** (`processors/document_processor.py`) : Purifie le LaTeX (`pylatexenc`), extrait les métadonnées PDF (`PyMuPDF`) et isole les Sections Académiques.
3. **Chunking Multi-Stratégie** (`processors/semantic_chunker.py`) : Fragmente les documents par Sections (Section-Aware) et préserve l'héritage d'arbres documentaires (512 tokens).
4. **Embeddings E5** (`processors/embedding_manager.py`) : Convertit les concepts en vecteurs mathématiques (1024d) via `intfloat/multilingual-e5-large` avec préfixage directionnel (`passage:` / `query:`).
5. **Indexation Vectorielle Qdrant** (`processors/qdrant_manager.py`) : Moteur HNSW ultra-rapide optimisé sur Produit Scalaire (Dot Product) pour les millisecondes (SLA P95 < 4s).
6. **Temporal RAG** (`processors/temporal_retriever.py`) : Fonction mathématique de décroissance exponentielle (Decay Function) luttant contre la "Fraude Sémantique Temporelle" (pénalise les vieux papiers obsolètes face aux récents).
7. **GraphRAG Neo4j** (`processors/graph_manager.py`) : Implémente le moteur relationnel (Cypher) pour le PageRank Académique (trouver le document "Référence Périphérique" ultime qui est le plus cité).
8. **Orchestrateur LangGraph** (`processors/nexus_agents.py`) : Pipeline asynchrone gouvernant 3 agents experts (Chercheur, Critique, Rédacteur) forçant le LLM LLaMA 3 (Groq) Sonnet à tracer ses sources de façon in-text pure.
9. **Évaluation MLOps Ragas** (`evaluation/ragas_evaluator.py`) : Thermomètre algorithmique (Assessment Model) vérifiant "hors ligne" et de façon autonome la totale "Faithfulness" des générations générées (Cible Audit MLOps > 0.88).
10. **Application Fullstack Web** (`api.py` & `app.py`) : Serveur REST Asynchrone FastAPI + Interface Web UI Streamlit "Moderne/Classique" (Design Neumorphique / Academia).

## 📦 Installation et Lancement

### 1. Pré-Requis
- Python 3.10+
- Docker Desktop (Pour l'orchestration Qdrant et Neo4j)
- Clé API Groq (LLaMA 3 (Groq))

### 2. Démarrer les Bases de Données (Couches Persistance)
Le projet requiert le Hub Vectoriel et le Hub Graphe locaux.
```bash
docker-compose up -d
```

### 3. Installation des Dépendances
```bash
pip install -r requirements.txt
```

### 4. Configuration API Backstage
Créer un fichier `.env` à la racine de l'application (ou injecter les variables d'environnement dans le cluster) :
```env
# Clé LLM Magistrale (Cerveau Cognitif)
GROQ_API_KEY=sk-ant-api03...

# Clés de Collecte Open Patent Services (La veille de R&D Hardware Nvidia/Apple/Meta)
EPO_CONSUMER_KEY=votre_cle
EPO_CONSUMER_SECRET=votre_secret

# Pour la montée en charge GitHub Connectors
GITHUB_TOKEN=ghp_...
```

### 5. Démarrage de la Plateforme NEXUS
Le système fonctionne en microservices (Parallélisme Processus ASGI Uvicorn).

**Lancer le Cerveau Logique (Backend API) :**
```bash
python api.py
# Tourne sur http://localhost:8000
```

**Lancer l'Interface Analyste Humain (Frontend UI) :**
```bash
streamlit run app.py
# Ouvre http://localhost:8501
```

## 🧠 Stack Technologique (Détails Spécification)
- **RAG & Agents** : `LangChain`, `LangGraph`, `langchain-groq`
- **Machine Learning (Spatial)** : `Sentence-Transformers`, `PyTorch` (`intfloat/multilingual-e5-large`)
- **Bases de données (Vectors & Graphs)** : `Qdrant` (HNSW Dot-Product), `Neo4j` (Cypher Graph Database Merge)
- **Web & Frontale** : `FastAPI`, `Streamlit`
- **ETL, NLP & Extracteurs** : `PyMuPDF` (ArXiv Reader), `BeautifulSoup4` (XML/HTML), `Feedparser` (RSS)
- **Validation MLOps** : `Ragas` (Retrieval Augmented Generation Assessment), `HuggingFace Datasets`

---
*Ce projet constitue le sommet RAG "Zero-Hallucination" en phase industrielle, conçu initialement pour le projet de Soutenance IA Simplon.*
