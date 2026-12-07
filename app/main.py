"""API FastAPI exposant le RAG Puls-Events."""
import logging
import secrets
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.rag_chain import RAGChain
from app.schemas import (
    AskRequest,
    AskResponse,
    HealthResponse,
    RebuildRequest,
    RebuildResponse,
)
from utils import config
from utils.config import APP_TITLE, CORS_ORIGINS, LOOKAHEAD_DAYS, MODEL_NAME, TARGET_CITY
from utils.indexing import run_indexing
from utils.vector_store import VectorStoreManager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# --- État applicatif (chargé au startup, partagé entre requêtes) ---
state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("🚀 Démarrage de l'API Puls-Events")
    vs = VectorStoreManager()
    if vs.size == 0:
        logger.warning(
            "⚠️  Index FAISS vide. Lance `python -m scripts.indexer` ou POST /rebuild "
            "pour le construire."
        )
    state["vector_store"] = vs
    state["rag_chain"] = RAGChain(vector_store=vs)
    yield
    logger.info("🛑 Arrêt de l'API")


app = FastAPI(
    title=APP_TITLE,
    description=f"API RAG pour recommander des événements culturels à venir à {TARGET_CITY} "
    f"(fenêtre de {LOOKAHEAD_DAYS} jours) à partir des données Open Agenda.",
    version="0.1.0",
    lifespan=lifespan,
)

# CORS — limité aux origines configurées (CORS_ORIGINS). En production le frontend
# passe par le proxy nginx (même origine), donc CORS ne sert qu'au dev.
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "Authorization"],
)

_bearer = HTTPBearer(auto_error=False)


def require_admin(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
) -> None:
    """Vérifie le jeton admin (comparaison à temps constant)."""
    expected = config.ADMIN_TOKEN
    if not expected:
        raise HTTPException(status_code=503, detail="Endpoint désactivé : ADMIN_TOKEN non défini.")
    provided = credentials.credentials if credentials else ""
    if not secrets.compare_digest(provided.encode(), expected.encode()):
        raise HTTPException(
            status_code=401,
            detail="Jeton admin invalide ou manquant.",
            headers={"WWW-Authenticate": "Bearer"},
        )


# --- Endpoints ---


@app.get("/health", response_model=HealthResponse, tags=["Système"])
def health() -> HealthResponse:
    vs: VectorStoreManager = state.get("vector_store")
    return HealthResponse(
        status="ok",
        index_size=vs.size if vs else 0,
        model=MODEL_NAME,
    )


@app.post("/ask", response_model=AskResponse, tags=["RAG"])
def ask(req: AskRequest) -> AskResponse:
    """Pose une question et renvoie une réponse augmentée + sources."""
    vs: VectorStoreManager = state.get("vector_store")
    if vs is None or vs.size == 0:
        raise HTTPException(
            status_code=503,
            detail="Index FAISS vide ou non chargé. Appelle POST /rebuild d'abord.",
        )
    rag: RAGChain = state["rag_chain"]
    result = rag.ask(req.question)
    return AskResponse(**result)


@app.post(
    "/rebuild",
    response_model=RebuildResponse,
    tags=["Admin"],
    dependencies=[Depends(require_admin)],
)
def rebuild(req: RebuildRequest = RebuildRequest()) -> RebuildResponse:
    """Reconstruit l'index FAISS à partir d'Open Agenda (ou d'un snapshot local)."""
    try:
        n_chunks = run_indexing(
            city=TARGET_CITY,
            lookahead_days=LOOKAHEAD_DAYS,
            use_snapshot=req.use_snapshot,
        )
    except Exception as e:
        logger.exception("Erreur pendant /rebuild")
        raise HTTPException(status_code=500, detail="Erreur pendant la reconstruction.") from e

    if n_chunks == 0:
        raise HTTPException(status_code=500, detail="L'indexation n'a produit aucun chunk.")

    # Recharge le manager pour refléter le nouvel index
    new_vs = VectorStoreManager()
    state["vector_store"] = new_vs
    state["rag_chain"] = RAGChain(vector_store=new_vs)

    return RebuildResponse(
        rebuilt=True,
        n_chunks=n_chunks,
        message=f"Index reconstruit avec {n_chunks} chunks.",
    )


@app.get("/", tags=["Système"])
def root() -> dict:
    return {
        "name": APP_TITLE,
        "docs": "/docs",
        "endpoints": ["/health", "/ask (POST)", "/rebuild (POST)"],
    }
