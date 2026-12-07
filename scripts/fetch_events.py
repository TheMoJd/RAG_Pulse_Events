"""Download upcoming Open Agenda events for a city and save them as a raw snapshot.

The snapshot lands in data/raw/events_<city>_<YYYY-MM-DD>.json (git-ignored) and can
then be indexed offline with `python -m scripts.indexer --use-snapshot`.

Source: the public Opendatasoft dataset `evenements-publics-openagenda`
(no API key needed). Records may contain organizers' contact details: keep
snapshots local, do not commit them.

Usage:
    python -m scripts.fetch_events                       # TARGET_CITY / LOOKAHEAD_DAYS from .env
    python -m scripts.fetch_events --city Lyon --lookahead-days 60
"""
import argparse
import logging
import sys

from utils.config import LOOKAHEAD_DAYS, RAW_DATA_DIR, TARGET_CITY
from utils.openagenda_loader import fetch_city_events


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--city", default=TARGET_CITY)
    parser.add_argument("--lookahead-days", type=int, default=LOOKAHEAD_DAYS)
    args = parser.parse_args()

    events = fetch_city_events(
        city=args.city,
        lookahead_days=args.lookahead_days,
        save_snapshot=True,
        snapshot_dir=RAW_DATA_DIR,
    )
    return 0 if events else 1


if __name__ == "__main__":
    sys.exit(main())
