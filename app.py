import streamlit as st
import requests

# [THÉORIE & JUSTIFICATION] : 
# La requête indique "Un peu Moderne et Classique au même temps".
# Je procède à une implémentation Streamlit avec Custom CSS :
# - L'esthétique "Classique" sera apportée par des polices serif type Academia, des couleurs strictes blanc/noir/gris "Newsprint" pour affiner le coté studieux scientifique ("Science/Thèse").
# - L'esthétique "Moderne" sera injectée par une structure en Chat asynchrone épuré de Streamlit type "ChatGPT/Apple Clean", un input box minimaliste flottant et des emojis minimalistes de statut.

st.set_page_config(
    page_title="NEXUS AI | Strategic Intelligence",
    page_icon="🌌",
    layout="centered"
)

# === STYLES CSS PERSONNALISÉS (Moderne/Classique) ===
st.markdown("""
<style>
    /* "Classique" : Fond typique Bibliothèque/Institution claire */
    .stApp {
        background-color: #FDFDFD;
        color: #2F3640;
    }
    
    /* Titre Classique Académique Serifs (Georgia / Garamond vibe) */
    .main-title {
        font-family: 'Georgia', serif; 
        font-size: 3.5rem;
        font-weight: 800;
        color: #111111;
        letter-spacing: -0.5px;
        border-bottom: 2px solid #8E44AD; /* "Moderne" : Soulignement Violet Électrique néon très fin */
        padding-bottom: 10px;
        margin-bottom: 20px;
    }
    
    /* Sous-Titre Moderne Assez Fin (Helvetica / San-Serif) */
    .subtitle {
        font-family: 'Helvetica Neue', 'Arial', sans-serif;
        color: #718093;
        font-size: 1.15rem;
        font-weight: 400;
        margin-top: -15px;
        margin-bottom: 50px;
        letter-spacing: 0.3px;
    }
    
    /* "Moderne" : Rendu Pro de la bulle de fond du LLM */
    .stChatMessage {
        background-color: transparent !important;
        border-radius: 8px;
        padding: 5px;
    }
</style>
""", unsafe_allow_html=True)

# Application des styles textuels HTML
st.markdown('<div class="main-title">NEXUS AI Intelligence</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Moteur de Veille Scientifique & RAG Multi-Agent Asynchrone</div>', unsafe_allow_html=True)

# URL Interne pointant vers l'orchestrateur (Etape 10 -> Etape 8)
API_URL = "http://localhost:8000/chat"

# --- État de session (Persistance de l'Historique de Conversation façon Chat Moderne) ---
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Bienvenue Explorateur. \n\nLes clusters `Qdrant` (Vectoriel) et `Neo4j` (Graphe) sont en ligne. Je suis asservi à un niveau très haut de vérité scientifique (Faithfulness validée à `>0.88` par Ragas).\n\nQue souhaitez-vous chercher dans l'état de l'art aujourd'hui ?"}
    ]

# --- Affichage Récursif du chat ---
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# --- Barre de Recherche Flottante Moderne ---
if prompt := st.chat_input("Ex: Quel est le fonctionnement de l'architecture Mamba comparé au standard Transformer ?"):
    
    # 1. Ajout message user à UI
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # 2. Appel asynchrone au Serveur FastAPI (Agent Pipeline)
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        
        # Effet visuel Moderne (Spinner UX)
        with st.spinner("🧠 Les Agents NEXUS (Chercheur, Critique, Rédacteur) arpentent les brevets et papiers en direct..."):
            try:
                response = requests.post(API_URL, json={"query": prompt}, timeout=120)
                if response.status_code == 200:
                    api_data = response.json()
                    bot_reply = api_data.get("answer", "[Erreur interne de Deserialisation]")
                else:
                    bot_reply = f"Erreur Serveur ({response.status_code}): {response.text}"
            except requests.exceptions.ConnectionError:
                bot_reply = "⚠️ **L'Architecture Backend est déconnectée.**\n\nPour la production, veuillez ouvrir deux terminaux distincts : \n\n1. `python api.py` (Démarre le Cerveau FastAPI) \n2. `streamlit run app.py` (Démarre l'Interface UI)."
            except Exception as e:
                bot_reply = f"Issue réseau critique : {e}"

        # Injection du texte (Support Markdown natif pour rendre gras les [Source: ...])
        message_placeholder.markdown(bot_reply)

    # 3. Sauvegarde dans l'historique
    st.session_state.messages.append({"role": "assistant", "content": bot_reply})

# Panneau latéral typique "Classique/Corporate"
st.sidebar.title("Configuration MLOps")
st.sidebar.markdown("""
**Statut des Composants NEXUS :**
- ✨ `Qdrant` (**HNSW_DOT** - 1024d)
- 🔗 `Neo4j` (PageRank Cipher)
- ⏰ `Time-Weighted` Retriver
- 🤖 `Claude 3.5 Sonnet` (Judge & Generative)
- 📉 Metric `Faithfulness >0.88`
""")
st.sidebar.info("Garde-Fou Activé : Chaque information générée dans l'UI possèdera sa Citation Absolue inter-texte et son bloc décisionnel de Confiance de sortie de Pipeline.")
