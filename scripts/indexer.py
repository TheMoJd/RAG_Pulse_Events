"""
CLI d'indexation: récupère les événements Open Agenda pour la ville cible
(Paris par défaut), les vectorise via Mistral et construit l'index FAISS
persisté dans `vector_db/`.

Usage:
    python -m scripts.indexer                  # fetch live + index
    python -m scripts.indexer --use-snapshot   # repart du dernier snapshot data/raw/
    python -m scripts.indexer --lookahead-days 60 # fenêtre d'anticipation personnalisée
    python -m scripts.indexer --city "Lyon"    # autre ville (override .env)
"""
import argparse
import logging
import sys

from utils.config import LOOKAHEAD_DAYS, TARGET_CITY
from utils.indexing import run_indexing


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    parser = argparse.ArgumentParser(description="Indexer Puls-Events RAG")
    parser.add_argument("--city", default=TARGET_CITY, help=f"Ville cible (par défaut: {TARGET_CITY})")
    parser.add_argument(
        "--lookahead-days",
        type=int,
        default=LOOKAHEAD_DAYS,
        help=f"Fenêtre d'anticipation en jours (par défaut: {LOOKAHEAD_DAYS})",
    )
    parser.add_argument(
        "--use-snapshot",
        action="store_true",
        help="Repart du snapshot le plus récent au lieu de fetch l'API",
    )
    args = parser.parse_args()

    logging.info("=== Indexation Puls-Events ===")
    logging.info(f"  ville: {args.city}")
    logging.info(f"  fenêtre: {args.lookahead_days} jours à venir")
    logging.info(f"  source: {'snapshot local' if args.use_snapshot else 'API live'}")

    n = run_indexing(args.city, args.lookahead_days, args.use_snapshot)
    if n > 0:
        logging.info(f"✅ Indexation terminée: {n} chunks dans l'index FAISS.")
        return 0
    logging.error("❌ Indexation échouée ou vide.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
