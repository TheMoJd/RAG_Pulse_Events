"""Indexing pipeline shared by the CLI (scripts/indexer.py) and POST /rebuild."""
import logging

from utils.config import RAW_DATA_DIR
from utils.openagenda_loader import (
    events_to_documents,
    fetch_city_events,
    load_latest_snapshot,
)
from utils.vector_store import VectorStoreManager

logger = logging.getLogger(__name__)


def run_indexing(city: str, lookahead_days: int, use_snapshot: bool) -> int:
    """Pipeline complet: events → documents → chunks → embeddings → FAISS."""
    if use_snapshot:
        events = load_latest_snapshot(RAW_DATA_DIR)
        if not events:
            logger.error(f"Aucun snapshot trouvé dans {RAW_DATA_DIR}. Lance sans --use-snapshot.")
            return 0
    else:
        events = fetch_city_events(city=city, lookahead_days=lookahead_days, save_snapshot=True)

    if not events:
        logger.warning("Aucun événement à indexer.")
        return 0

    documents = events_to_documents(events)
    if not documents:
        logger.error("Aucun document valide après conversion.")
        return 0

    vs = VectorStoreManager()
    vs.build_index(documents)
    return vs.size
