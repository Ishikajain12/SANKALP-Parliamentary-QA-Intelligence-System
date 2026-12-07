"""The single shared MongoDB connection factory."""
from __future__ import annotations

from functools import lru_cache

from pymongo import MongoClient
from pymongo.database import Database

from app.config.settings import settings


@lru_cache(maxsize=1)
def get_database() -> Database:
    """Return the configured database without connecting until it is used."""
    client = MongoClient(settings.mongodb_uri, serverSelectionTimeoutMS=5_000)
    return client[settings.mongodb_database]
