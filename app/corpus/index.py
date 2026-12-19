"""Transactional registry and isolated LlamaIndex PGVector stores."""

import re
from pathlib import Path
from typing import Annotated

import numpy as np
import sqlalchemy as sa
from llama_index.core.schema import TextNode
from llama_index.core.vector_stores.types import FilterOperator
from llama_index.vector_stores.postgres import PGVectorStore
from pydantic import BaseModel, ConfigDict, Field, field_validator
from sqlalchemy.dialects import postgresql
from sqlalchemy.ext.asyncio import create_async_engine

from app.config import Settings
from app.corpus.manifest import TOKEN_PATTERN, DocumentSpec, Token, Version, resolve_under
from app.indexing.stores import HNSW_KWARGS

SCHEMA_PATTERN = r"maintidoc_corpus(?:_[a-z0-9]{1,24})?"
SCOPE_LOCK = "maintidoc:corpus:"
# A missing, null, empty or malformed list never grants membership.
INVALID_GROUPS = '$[*] ? (@.type() != "string" || !(@ like_regex "' + TOKEN_PATTERN + '"))'


class SearchScope(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    equipment_type: Token | None = None
    document_id: Token | None = None
    document_version: Version | None = None
    access_groups: Annotated[tuple[Token, ...], Field(max_length=32)] | None = None

    @field_validator("access_groups")
    @classmethod
    def deduplicate(cls, groups: tuple[str, ...] | None) -> tuple[str, ...] | None:
        return tuple(sorted(set(groups))) if groups is not None else None


class CorpusVectorStore(PGVectorStore):
    """Use typed bound values for all corpus metadata filter operands."""

    @staticmethod
    def document_id_column(metadata):
        # LlamaIndex reserves the outer document_id for ref_doc_id. A node
        # imported without a source relationship keeps its ID in _node_content.
        serialized = sa.cast(metadata["_node_content"].astext, postgresql.JSONB)
        return sa.func.coalesce(
            sa.func.nullif(metadata["document_id"].astext, "None"),
            serialized["metadata"]["document_id"].astext,
        )

    def _build_filter_clause(self, filter_):
        column = self._table_class.metadata_[filter_.key]
        if filter_.operator == FilterOperator.EQ:
            value = (
                self.document_id_column(self._table_class.metadata_)
                if filter_.key == "document_id"
                else column.astext
            )
            return value == str(filter_.value)
        if filter_.operator == FilterOperator.IN:
            return column.astext.in_(filter_.value)
        if filter_.operator == FilterOperator.ANY and filter_.key == "access_groups":
            return column.has_any(postgresql.array(filter_.value))
        raise ValueError("Opérateur de filtrage inconnu pour le corpus.")

    def _recursively_apply_filters(self, filters):
        groups = self._table_class.metadata_["access_groups"]
        valid_groups = sa.and_(
            sa.func.jsonb_typeof(groups) == "array",
            groups != sa.cast(sa.literal("[]"), postgresql.JSONB),
            ~sa.func.jsonb_path_exists(groups, sa.cast(INVALID_GROUPS, postgresql.JSONPATH)),
        )
        if not filters.filters:
            return valid_groups
        return sa.and_(valid_groups, super()._recursively_apply_filters(filters))


class CorpusIndex:
    """One independent PostgreSQL schema and one dedicated file root."""

    def __init__(self, settings: Settings, schema: str, root: Path) -> None:
        if not re.fullmatch(SCHEMA_PATTERN, schema):
            raise ValueError("Le schéma doit être maintidoc_corpus ou maintidoc_corpus_<suffixe>.")
        self.settings = settings
        self.schema = schema
        self.root = root.resolve()
        location = sa.engine.make_url(settings.database_url)
        # The pinned PGVectorStore uses SET with bound values for HNSW.
        # psycopg2 binds them client-side, as in the existing Part I store.
        self.url = location.set(drivername="postgresql+psycopg2")
        self.text = self._make_store(
            "text", settings.pgvector_text_dim, settings.pgvector_hybrid_search
        )
        self.images = self._make_store("images", settings.pgvector_image_dim, False)
        self.catalog = sa.Table(
            "documents",
            sa.MetaData(),
            sa.Column("document_id", sa.String, primary_key=True),
            sa.Column("document_version", sa.String, primary_key=True),
            sa.Column("sha256", sa.String, nullable=False, unique=True),
            sa.Column("record", postgresql.JSONB, nullable=False),
            schema=schema,
        )
        self._ready = False

    def _make_store(self, name: str, dimension: int, hybrid: bool) -> CorpusVectorStore:
        async_url = self.url.set(drivername="postgresql+asyncpg")
        return CorpusVectorStore(
            connection_string=self.url,
            async_connection_string=async_url,
            engine=sa.create_engine(self.url, hide_parameters=True),
            async_engine=create_async_engine(async_url, hide_parameters=True),
            table_name=name,
            schema_name=self.schema,
            embed_dim=dimension,
            hybrid_search=hybrid,
            text_search_config=self.settings.pgvector_text_search_config,
            use_jsonb=True,
            hnsw_kwargs=HNSW_KWARGS.copy(),
            initialization_fail_on_error=True,
        )

    @property
    def profile(self) -> dict:
        settings = self.settings
        return {
            "pipeline_version": 1,
            "embedding_model": settings.embedding_model,
            "embedding_dim": settings.pgvector_text_dim,
            "embedding_max_length": settings.embedding_max_length,
            "clip_model": settings.clip_model,
            "clip_pretrained": settings.clip_pretrained,
            "clip_dim": settings.pgvector_image_dim,
            "hybrid": settings.pgvector_hybrid_search,
            "text_search_config": settings.pgvector_text_search_config,
        }

    def initialize(self) -> None:
        if self._ready:
            return
        engine = sa.create_engine(self.url, hide_parameters=True)
        try:
            with engine.begin() as conn:
                self._lock(conn, "schema")
                self.text._initialize()
                self.images._initialize()
                self.catalog.create(conn, checkfirst=True)
                for store in (self.text, self.images):
                    table = store._table_class.__table__
                    sa.Index(f"{table.name}_node_identity", table.c.node_id, unique=True).create(
                        conn, checkfirst=True
                    )
        finally:
            engine.dispose()
        self._ready = True

    def _lock(self, conn, name: str) -> None:
        conn.execute(
            sa.text("SELECT pg_advisory_xact_lock(hashtextextended(:key, 0))"),
            {"key": SCOPE_LOCK + self.schema + ":" + name},
        )

    def _key_where(self, spec: DocumentSpec):
        return sa.and_(
            self.catalog.c.document_id == spec.document_id,
            self.catalog.c.document_version == spec.document_version,
        )

    def get_record(self, spec: DocumentSpec) -> dict | None:
        self.initialize()
        with self.text.client.connect() as conn:
            return conn.scalar(sa.select(self.catalog.c.record).where(self._key_where(spec)))

    def records(self) -> list[dict]:
        self.initialize()
        with self.text.client.connect() as conn:
            return list(
                conn.scalars(
                    sa.select(self.catalog.c.record).order_by(
                        self.catalog.c.document_id, self.catalog.c.document_version
                    )
                )
            )

    def matching_sha(self, spec: DocumentSpec) -> tuple[str, str] | None:
        self.initialize()
        with self.text.client.connect() as conn:
            row = conn.execute(
                sa.select(self.catalog.c.document_id, self.catalog.c.document_version).where(
                    self.catalog.c.sha256 == spec.sha256
                )
            ).first()
        return tuple(row) if row else None

    def publish(
        self,
        spec: DocumentSpec,
        record: dict,
        text_nodes: list[TextNode],
        image_nodes: list[TextNode],
        *,
        expected: dict | None,
    ) -> bool:
        self.initialize()
        self._validate_nodes(spec, record, text_nodes, image_nodes)
        with self.text._session.begin() as session:
            # Serialize catalog writes, including checksum uniqueness and profile checks.
            self._lock(session, "publication")
            current = session.scalar(sa.select(self.catalog.c.record).where(self._key_where(spec)))
            if current and current["spec"] == record["spec"] and current != expected:
                return False
            if current != expected:
                raise ValueError(
                    "Version modifiée depuis le début de l’ingestion. Relancer la commande."
                )
            profile = session.scalar(sa.select(self.catalog.c.record).limit(1))
            if profile and profile["profile"] != self.profile:
                raise ValueError("Le profil d’embeddings exige un nouveau schéma isolé.")
            for store, nodes in ((self.text, text_nodes), (self.images, image_nodes)):
                table = store._table_class
                session.execute(
                    sa.delete(table).where(
                        store.document_id_column(table.metadata_) == spec.document_id,
                        table.metadata_["document_version"].astext == spec.document_version,
                    )
                )
                session.add_all([store._node_to_table_row(node) for node in nodes])
            session.execute(
                postgresql.insert(self.catalog)
                .values(
                    document_id=spec.document_id,
                    document_version=spec.document_version,
                    sha256=spec.sha256,
                    record=record,
                )
                .on_conflict_do_update(
                    index_elements=[self.catalog.c.document_id, self.catalog.c.document_version],
                    set_={"sha256": spec.sha256, "record": record},
                )
            )
        return True

    def _validate_nodes(
        self, spec: DocumentSpec, record: dict, texts: list[TextNode], images: list[TextNode]
    ) -> None:
        if record["profile"] != self.profile or not texts:
            raise ValueError("Profil d’index incompatible ou document sans passage textuel.")
        release = resolve_under(self.root, record["release"])
        source = resolve_under(release, "source.pdf")
        if not source.is_file():
            raise ValueError("Source PDF absente de la publication.")
        expected = spec.model_dump(mode="json")
        if record["spec"] != expected:
            raise ValueError("Métadonnées incohérentes dans la publication.")
        if (record["stats"]["text_nodes"], record["stats"]["visual_nodes"]) != (
            len(texts),
            len(images),
        ):
            raise ValueError("Comptes de nœuds incohérents.")
        unique_ids: set[str] = set()
        for nodes, dim in (
            (texts, self.settings.pgvector_text_dim),
            (images, self.settings.pgvector_image_dim),
        ):
            for node in nodes:
                metadata = node.metadata
                if (
                    metadata.get("element_id") != node.node_id
                    or node.node_id in unique_ids
                    or any(metadata.get(key) != value for key, value in expected.items())
                    or type(metadata.get("page")) is not int
                    or not 1 <= metadata["page"] <= record["stats"]["pages"]
                    or (metadata.get("content_type") == "image") != (nodes is images)
                    or len(node.get_embedding()) != dim
                    or not np.isfinite(node.get_embedding()).all()
                ):
                    raise ValueError("Nœud, source ou vecteur de la publication invalide.")
                unique_ids.add(node.node_id)
                if media_path := metadata.get("image_path"):
                    media = resolve_under(self.root, media_path)
                    if not media.is_relative_to(release / "media") or not media.is_file():
                        raise ValueError("Fichier d’image hors de sa publication ou absent.")
                elif nodes is images:
                    raise ValueError("Image originale absente.")
