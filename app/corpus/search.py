"""Filtered multidocument retrieval and evidence-bound local RAG answers."""

import base64
import json
import logging
import re
from io import BytesIO
from pathlib import Path
from urllib.parse import urlsplit

from langchain_core.messages import HumanMessage
from llama_index.core.vector_stores.types import (
    FilterCondition,
    FilterOperator,
    MetadataFilter,
    MetadataFilters,
    VectorStoreQuery,
    VectorStoreQueryMode,
)
from PIL import Image
from pydantic import BaseModel, Field, ValidationError

from app.corpus.index import CorpusIndex, SearchScope
from app.corpus.manifest import resolve_under
from app.images.clip_encoder import ClipEncoder
from app.indexing.embedder import unload_query_embedder
from app.llm_factory import get_llm, get_vlm
from app.rag.retriever import RetrievedNode, _apply_budget, _to_retrieved_node, retrieve
from app.rag.service import REFUSAL_TEXT, Citation, RAGAnswer, detect_injection

PROMPT_VERSION = "corpus_answer_v1"
PROMPT = Path(__file__).resolve().parents[2] / "prompts" / f"{PROMPT_VERSION}.md"
SOURCE = re.compile(r"\[S([1-9][0-9]{0,2})\]", re.IGNORECASE)
SOURCE_LIKE = re.compile(r"\[(?:s\s*[0-9][^\]]*|p(?:age)?\.?\s*\d[^\]]*)\]", re.IGNORECASE)
logger = logging.getLogger(__name__)


class CorpusAnswer(RAGAnswer):
    index_scope: str
    index_profile: dict = Field(default_factory=dict)


class VisualDraft(BaseModel):
    answer: str
    source_ids: list[str]


def metadata_filters(scope: SearchScope) -> MetadataFilters:
    terms = [
        MetadataFilter(key=field, value=value)
        for field in ("equipment_type", "document_id", "document_version")
        if (value := getattr(scope, field)) is not None
    ]
    if scope.access_groups:
        terms.append(
            MetadataFilter(
                key="access_groups", value=list(scope.access_groups), operator=FilterOperator.ANY
            )
        )
    return MetadataFilters(filters=terms, condition=FilterCondition.AND)


def _present_paths(index: CorpusIndex, nodes: list[RetrievedNode]) -> list[RetrievedNode]:
    for node in nodes:
        if node.image_path:
            node.image_path = str(resolve_under(index.root, node.image_path))
    return nodes


def _local_ollama(index: CorpusIndex) -> bool:
    return index.settings.llm_provider == "ollama" and urlsplit(
        index.settings.ollama_base_url
    ).hostname in {"localhost", "127.0.0.1", "::1"}


def _exact_ocr_matches(
    index: CorpusIndex, term: str, filters: MetadataFilters, k: int
) -> list[RetrievedNode]:
    result = index.text.query(
        VectorStoreQuery(
            query_str=term,
            mode=VectorStoreQueryMode.TEXT_SEARCH,
            similarity_top_k=min(k, 10),
            filters=MetadataFilters(
                filters=[
                    filters,
                    MetadataFilter(key="text_origin", value="ocr"),
                    MetadataFilter(key="content_type", value="text"),
                ],
                condition=FilterCondition.AND,
            ),
        )
    )
    exact = re.compile(rf"\b{re.escape(term)}\b", re.IGNORECASE)
    return [
        _to_retrieved_node(node, score)
        for node, score in zip(result.nodes or [], result.similarities or [], strict=True)
        if exact.search(node.get_content())
    ]


def search_text(
    index: CorpusIndex,
    question: str,
    scope: SearchScope,
    *,
    k: int = 5,
    mode: str = "hybrid",
    content_type: str | None = None,
) -> list[RetrievedNode]:
    if not question.strip() or k < 1 or scope.access_groups == ():
        return []
    index.initialize()
    settings = index.settings.model_copy(
        update={
            "rag_max_nodes": min(k, 10),
            "rag_query_expansion": index.settings.rag_query_expansion and _local_ollama(index),
        }
    )
    if settings.device != "cpu" and settings.embed_query_device != "cpu":
        settings = settings.model_copy(update={"embed_query_device": "cpu"})
    filters = metadata_filters(scope)
    result = retrieve(
        question,
        settings=settings,
        mode=mode,
        k=k,
        content_type=content_type,
        query_store=index.text,
        metadata_filters=filters,
    )
    nodes = result.nodes
    term = question.strip()
    if (
        result.refused
        and mode == "hybrid"
        and settings.pgvector_hybrid_search
        and content_type in (None, "text")
        and term.isalnum()
    ):
        # A rare OCR token can match exactly while falling below the semantic threshold.
        nodes = _apply_budget(
            _exact_ocr_matches(index, term, filters, k),
            settings.rag_max_nodes,
            settings.rag_context_budget_tokens,
        )
    return _present_paths(index, nodes)


def _validate_input_image(path: Path) -> None:
    if not path.is_file() or path.stat().st_size > 12 * 1024**2:
        raise ValueError("Image absente ou supérieure à 12 Mio.")
    with Image.open(path) as source:
        if source.width * source.height > 20_000_000:
            raise ValueError("Image trop grande pour la recherche visuelle.")


def search_image(
    index: CorpusIndex,
    image: Path,
    scope: SearchScope,
    *,
    k: int = 5,
) -> list[RetrievedNode]:
    if k < 1 or scope.access_groups == ():
        return []
    _validate_input_image(image)
    index.initialize()
    # Keep query-time CLIP separate from Ollama, which may already occupy the GPU.
    encoder = ClipEncoder(index.settings.model_copy(update={"device": "cpu"}))
    try:
        vector = encoder.encode_images([image])[0].tolist()
    finally:
        encoder.unload()
    return search_visual_vector(index, vector, scope, k=k)


def search_visual_vector(
    index: CorpusIndex,
    vector: list[float],
    scope: SearchScope,
    *,
    k: int,
) -> list[RetrievedNode]:
    if k < 1 or scope.access_groups == ():
        return []
    index.initialize()
    result = index.images.query(
        VectorStoreQuery(
            query_embedding=vector, similarity_top_k=min(k, 10), filters=metadata_filters(scope)
        )
    )
    return _present_paths(
        index,
        [
            _to_retrieved_node(node, score)
            for node, score in zip(result.nodes or [], result.similarities or [], strict=True)
        ],
    )


def _source_rows(nodes: list[RetrievedNode]) -> list[dict]:
    return [
        {
            "source": f"S{number}",
            "document_id": node.document_id,
            "document_version": node.document_version,
            "page": node.page,
            "element_id": node.element_id,
            "equipment_type": node.equipment_type,
            "equipment_id": node.equipment_id,
            "content_type": node.content_type,
            "text": node.text,
        }
        for number, node in enumerate(nodes, start=1)
    ]


def verify_citations(text: str, nodes: list[RetrievedNode]) -> list[Citation]:
    if any(not SOURCE.fullmatch(match[0]) for match in SOURCE_LIKE.finditer(text)):
        return []
    matches = list(dict.fromkeys(int(match[1]) for match in SOURCE.finditer(text)))
    if not matches or any(not 1 <= number <= len(nodes) for number in matches):
        return []
    citations = []
    for number in matches:
        node = nodes[number - 1]
        if not (node.document_id and node.document_version and node.element_id and node.page):
            return []
        citations.append(
            Citation(
                page=node.page,
                node_id=node.node_id,
                content_type=node.content_type,
                image_id=node.image_id,
                image_path=node.image_path,
                snippet=node.text[:180],
                full_text=node.text,
                table_id=node.table_id,
                document_id=node.document_id,
                document_version=node.document_version,
                element_id=node.element_id,
            )
        )
    return citations


def _image_message(prompt: str, nodes: list[RetrievedNode]) -> HumanMessage:
    content: list[dict] = [{"type": "text", "text": prompt}]
    for number, node in enumerate(nodes, start=1):
        if not node.image_path or node.content_type != "image":
            continue
        with Image.open(node.image_path) as source:
            image = source.convert("RGB")
            image.thumbnail((768, 768))
            output = BytesIO()
            image.save(output, format="JPEG", quality=85)
        content.append({"type": "text", "text": f"Image de la source [S{number}]."})
        encoded = base64.b64encode(output.getvalue()).decode("ascii")
        content.append(
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encoded}"}}
        )
        if len(content) >= 5:
            break
    return HumanMessage(content=content)


def _generate_visual(prompt: str, nodes: list[RetrievedNode], settings) -> str:
    prompt += (
        "\nRéponds avec un objet JSON contenant answer et source_ids. "
        "Écris une réponse brève en français. Place dans source_ids les identifiants "
        'des sources utilisées, par exemple ["S2"].'
    )
    schema = VisualDraft.model_json_schema()
    allowed = [f"S{number}" for number in range(1, len(nodes) + 1)]
    schema["properties"]["source_ids"]["items"]["enum"] = allowed
    response = (
        get_vlm(settings)
        .bind(
            format=schema,
            options={"temperature": 0.0, "num_predict": 300, "num_ctx": 4096},
        )
        .invoke([_image_message(prompt, nodes)])
    )
    try:
        draft = VisualDraft.model_validate_json(str(response.content))
    except ValidationError:
        return ""
    if not draft.answer.strip() or any(source not in allowed for source in draft.source_ids):
        return ""
    references = " ".join(f"[{source}]" for source in draft.source_ids)
    return f"{draft.answer.strip()} {references}".strip()


def answer_corpus(
    index: CorpusIndex,
    question: str,
    scope: SearchScope,
    *,
    image: Path | None = None,
) -> CorpusAnswer:
    information = {
        "index_scope": index.schema,
        "index_profile": index.profile,
        "prompt_version": PROMPT_VERSION,
        "provider": "ollama",
        "model": index.settings.ollama_vlm_model if image else index.settings.ollama_llm_model,
    }
    if not _local_ollama(index):
        return CorpusAnswer(
            answer="",
            error="Le corpus utilise Ollama local pour la génération.",
            **information,
        )
    nodes = search_text(index, question, scope)
    if image:
        nodes += search_image(index, image, scope, k=2)
    injection_detected = detect_injection(question) or any(
        detect_injection(node.text) for node in nodes
    )
    nodes = [
        node
        for node in nodes
        if not detect_injection(node.text) and node.text_origin != "scan_image"
    ]
    if not nodes:
        return CorpusAnswer(
            answer=REFUSAL_TEXT,
            refused=True,
            refusal_reason="no_evidence",
            injection_detected=injection_detected,
            **information,
        )
    prompt = PROMPT.read_text(encoding="utf-8").format(
        question=json.dumps(question, ensure_ascii=False),
        sources=json.dumps(_source_rows(nodes), ensure_ascii=False),
    )
    unload_query_embedder()
    try:
        if image:
            text = _generate_visual(prompt, nodes, index.settings)
        else:
            response = get_llm(index.settings, temperature=0.0).invoke(prompt)
            text = str(response.content).strip()
    except Exception as exc:  # never expose connection details, model payloads or keys
        logger.warning("Échec de la génération du corpus (%s)", type(exc).__name__)
        return CorpusAnswer(answer="", error="Génération locale indisponible.", **information)
    citations = verify_citations(text, nodes)
    if not citations:
        return CorpusAnswer(
            answer="Les sources récupérées ne permettent pas de vérifier la réponse."
            " Pouvez-vous préciser le modèle ou la version recherchés ?",
            refused=True,
            refusal_reason="unverified_citations",
            injection_detected=injection_detected,
            **information,
        )
    return CorpusAnswer(
        answer=text,
        citations=citations,
        images=list(
            dict.fromkeys(citation.image_path for citation in citations if citation.image_path)
        ),
        injection_detected=injection_detected,
        **information,
    )
