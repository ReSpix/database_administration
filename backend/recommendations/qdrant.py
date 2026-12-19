import os

from pydantic import BaseModel, ConfigDict
from qdrant_client import QdrantClient
from qdrant_client.models import Datatype, Distance, PointStruct, VectorParams

QDRANT_URL = os.getenv("QDRANT_URL", "http://qdrant:6333")
COLLECTION_NAME = "user_profiles_flavorgraph_binary"
VECTOR_SIZE = 300

client = QdrantClient(QDRANT_URL)


def init_qdrant():
    if not client.collection_exists(COLLECTION_NAME):
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.MANHATTAN, datatype=Datatype.UINT8),
        )
        print(f"Collection '{COLLECTION_NAME}' created.")


class VectorItem(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    vector: list[int] | None = None
    payload: dict | None = None
    score: float | None = None


class SearchQuery(BaseModel):
    vector: list[int]
    limit: int = 5


def _validate_binary_vector(vector: list[int] | None) -> None:
    if vector is None or len(vector) != VECTOR_SIZE or any(bit not in (0, 1) for bit in vector):
        raise ValueError(f"Expected {VECTOR_SIZE} binary coordinates (0 or 1)")


def upsert_point(item: VectorItem):
    _validate_binary_vector(item.vector)

    client.upsert(
        collection_name=COLLECTION_NAME,
        points=[PointStruct(id=item.id, vector=item.vector, payload=item.payload)],
    )


def search_similar(query: SearchQuery):
    _validate_binary_vector(query.vector)

    hits = client.query_points(
        collection_name=COLLECTION_NAME, query=query.vector, limit=query.limit
    )

    return [VectorItem.model_validate(hit) for hit in hits.points]
