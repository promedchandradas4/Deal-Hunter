"""Build the products vector store used by the Frontier agent's RAG.

    python -m dealhunter.vectorstore              # items_lite: quick, ~20k products
    python -m dealhunter.vectorstore --full       # items_full: much bigger and slower
    python -m dealhunter.vectorstore --limit 5000 # fewer items for a quick try

Downloads the curated Amazon product dataset from the Hugging Face Hub (ed-donner/items_lite or
items_full), encodes each product summary with all-MiniLM-L6-v2, and stores it in Chroma with
price and category metadata.
"""

import argparse
import logging
from pathlib import Path

from .config import Settings, get_settings

log = logging.getLogger(__name__)

CATEGORIES = ["Appliances", "Automotive", "Cell_Phones_and_Accessories", "Electronics", "Musical_Instruments",
              "Office_Products", "Tools_and_Home_Improvement", "Toys_and_Games"]
COLORS = ["red", "blue", "brown", "orange", "yellow", "green", "purple", "cyan"]


_clients: dict[str, object] = {}


def _client(path: Path):
    import chromadb

    key = str(path)
    if key not in _clients:
        _clients[key] = chromadb.PersistentClient(path=key)
    return _clients[key]


def get_collection(settings: Settings | None = None, create: bool = False):
    """The products collection, or None if it hasn't been built."""
    s = settings or get_settings()
    if not s.vector_db.exists() and not create:
        return None
    client = _client(s.vector_db)
    if create:
        return client.get_or_create_collection(s.collection)
    names = [c.name for c in client.list_collections()]
    return client.get_collection(s.collection) if s.collection in names else None


def build(full: bool = False, limit: int | None = None, settings: Settings | None = None) -> int:
    from sentence_transformers import SentenceTransformer
    from tqdm.auto import tqdm

    from .items import Item

    s = settings or get_settings()
    dataset = "ed-donner/items_full" if full else "ed-donner/items_lite"
    log.info("Downloading %s", dataset)
    train, _, _ = Item.from_hub(dataset)
    if limit:
        train = train[:limit]
    encoder = SentenceTransformer(s.encoder_model)
    collection = get_collection(s, create=True)
    for i in tqdm(range(0, len(train), 1000)):
        batch = [(i + offset, item) for offset, item in enumerate(train[i:i + 1000]) if item.summary]
        if not batch:
            continue
        documents = [item.summary for _, item in batch]
        vectors = encoder.encode(documents).astype(float).tolist()
        metadatas = [{"category": item.category, "price": item.price} for _, item in batch]
        ids = [f"doc_{index}" for index, _ in batch]  # ids follow the dataset position, so reruns can't collide
        collection.upsert(ids=ids, documents=documents, embeddings=vectors, metadatas=metadatas)
    log.info("Vector store has %d products", collection.count())
    return collection.count()


def plot_data(max_points: int = 1500, settings: Settings | None = None):
    """3D t-SNE projection of the products, coloured by category."""
    import numpy as np
    from sklearn.manifold import TSNE

    collection = get_collection(settings)
    if collection is None or collection.count() < 4:  # t-SNE needs a handful of points
        return None
    result = collection.get(include=["embeddings", "documents", "metadatas"], limit=max_points)
    vectors = np.array(result["embeddings"])
    colors = [COLORS[CATEGORIES.index(m["category"])] if m["category"] in CATEGORIES else "gray"
              for m in result["metadatas"]]
    reduced = TSNE(n_components=3, random_state=42, perplexity=min(30, len(vectors) - 1)).fit_transform(vectors)
    return result["documents"], reduced, colors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    print(f"Products in vector store: {build(args.full, args.limit):,}")


if __name__ == "__main__":
    main()
