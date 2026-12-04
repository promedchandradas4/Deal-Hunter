"""Measure how accurate the pricing ensemble is on held-out products (week 6-8 Tester).

    python -m dealhunter.evaluate --size 50

Uses the test split of ed-donner/items_lite. Prints average error, MSE and r², and opens the charts.
"""

import argparse
import logging

from .config import get_settings
from .ensemble_agent import EnsembleAgent
from .evaluator import Tester
from .items import Item
from .vectorstore import get_collection


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=50)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)

    settings = get_settings()
    ensemble = EnsembleAgent(get_collection(settings), settings)
    _, _, test = Item.from_hub("ed-donner/items_lite")

    def ensemble_pricer(item):
        return ensemble.price(item.summary or item.full or item.title).estimate

    Tester(ensemble_pricer, test, title="Deal Hunter Ensemble", size=args.size, workers=args.workers).run()


if __name__ == "__main__":
    main()
