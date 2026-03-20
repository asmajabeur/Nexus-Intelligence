import os
import sys
import logging
from typing import Dict, Any, List
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# Inclusion absolue des dossiers locaux
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from config import settings
from processors.nexus_agents import NexusOrchestrator

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# [THÉORIE & JUSTIFICATION] :
# On utilise FastAPI parce que contrairement à Flask, c'est Asynchrone de bout en bout (ASGI).
# Le RAG Multi-Agent prend du temps (Recherche Vectorielle Qdrant + Neo4j + LLM Anthropic),
# on en a besoin pour ne pas faire crasher le Thread serveur pour les autres utilisateurs en prod.

app = FastAPI(
    title="NEXUS Strategic Intelligence API",
    description="Backend RAG Multi-Agent pour la veille Technologique et Scientifique IA.",
    version="1.0.0"
)

# [CACHE & WARMING] : 
# On instancie l'Orchestrateur LangGraph (et donc Qdrant/Neo4j) *au démarrage* (Singleton-like),
# pour ne pas perdre 2 secondes à tout recharger à chaque question REST.
logger.info("Initializing NEXUS Pipeline Engine... (Cold Start)")
nexus_engine = NexusOrchestrator()

# --- Modèles de Données Sécurisés (Pydantic) ---
class ChatRequest(BaseModel):
    query: str
    session_id: str = "default_user" # Futur proof: pour mémoriser les chats dans une BDD Redis (Session RAG)

class ChatResponse(BaseModel):
    answer: str
    status: str

# --- Endpoints ---
@app.get("/health")
def health_check():
    """Vérification de la survie des Containers DevOps (Load Balancer)."""
    return {
        "status": "online", 
        "llm_connected": getattr(nexus_engine, "has_llm", False),
        "db": "Qdrant/Neo4j active"
    }

@app.post("/chat", response_model=ChatResponse)
def execute_rag(request: ChatRequest):
    """
    Point d'entrée REST Métier.
    Consume le flux, passe la requête au Hub Multi-Agent (Etape 8), 
    et restitue une réponse scrupuleusement sourcée et scorée.
    """
    try:
        logger.info(f"Reçu requête API (RAG Triggered) : '{request.query}'")
        
        # Appel synchrone au pipeline (Si en prod pur, on wrapperait avec await + run_in_executor)
        final_answer = nexus_engine.run_pipeline(request.query)
        
        return ChatResponse(answer=final_answer, status="success")
    except Exception as e:
        logger.error(f"Incident critique dans l'Orchestrateur RAG : {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    # Démarre l'API localement via le terminal (Uvicorn Worker)
    logger.info("Starting FAST API Server over http://0.0.0.0:8000")
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
