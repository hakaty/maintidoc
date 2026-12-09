from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # 127.0.0.1, not "localhost": on this Windows setup, resolving the
    # "localhost" hostname through getaddrinfo() can take over two minutes
    # (IPv6/VPN interference) even though the IPv4 address answers instantly.
    database_url: str = "postgresql://maintidoc:maintidoc@127.0.0.1:5432/maintidoc"

    llm_provider: Literal["ollama", "openrouter"] = "ollama"

    ollama_base_url: str = "http://127.0.0.1:11434"
    # M8 fix: the fresh-clone reproducibility test showed this needs to
    # match the actually-pulled Ollama tag -- "qwen2.5:7b-instruct" (no
    # quantization suffix) 404s unless that exact unquantized tag has
    # been pulled separately; the rest of the project (6 GB GPU sizing,
    # docs/NOTE_TECHNIQUE.md) consistently assumes the q3_K_M quantization.
    ollama_llm_model: str = "qwen2.5:7b-instruct-q3_K_M"
    ollama_vlm_model: str = "qwen2.5vl:3b"
    # Keeps the text LLM loaded in VRAM between questions (Ollama's own
    # default is 5 minutes) -- avoids a multi-second cold reload if the user
    # pauses between chat turns during a demo.
    ollama_keep_alive: str = "30m"

    openrouter_api_key: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    # M8: qwen-2.5-7b-instruct / qwen-2.5-vl-3b-instruct were removed from
    # OpenRouter's catalogue (404 Not Found). Replacements verified live
    # against GET https://openrouter.ai/api/v1/models on 2026-11-26.
    # OpenRouter model names change over time -- if these start 404ing,
    # re-check that endpoint and update OPENROUTER_LLM_MODEL/
    # OPENROUTER_VLM_MODEL in .env (no code change needed).
    openrouter_llm_model: str = "qwen/qwen3-30b-a3b-instruct-2507"
    openrouter_vlm_model: str = "qwen/qwen3-vl-8b-instruct"

    embedding_model: str = "BAAI/bge-m3"
    embedding_batch_size: int = 16
    embedding_max_length: int = 1024

    clip_model: str = "MobileCLIP-S2"
    clip_pretrained: str = "datacompdr"

    # "auto" picks cuda if available else cpu (logged, never silent); "cuda"/"cpu"
    # force that choice. embed_query_device overrides device for single-query
    # BGE-M3 embeddings only (e.g. run on CPU while the GPU holds the LLM).
    device: Literal["auto", "cuda", "cpu"] = "auto"
    embed_query_device: Literal["auto", "cuda", "cpu"] | None = None

    pgvector_text_table: str = "maintidoc_text"
    pgvector_image_table: str = "maintidoc_images"
    pgvector_text_dim: int = 1024
    pgvector_image_dim: int = 512
    pgvector_hybrid_search: bool = True
    pgvector_text_search_config: str = "french"

    rag_k: int = 8
    rag_max_nodes: int = 6
    rag_context_budget_tokens: int = 2500
    rag_min_score: float = 0.50
    rag_temperature: float = 0.1
    rag_num_predict: int = 600
    rag_num_ctx: int = 8192
    rag_query_expansion: bool = True
    rag_rrf_k: int = 60
    # Skip the (costly) expand_query LLM call when the original question's
    # own best_score is already this confident -- calibrated on the gold set,
    # see docs/05_rapport_rag.md section 0c.
    rag_expansion_skip_score: float = 0.65

    # Image search thresholds (M7.4 section 3, recalibrated M7.4b section 2
    # on a much larger/harder set: 51 perturbed figure crops + 20 "screen
    # photo" full-page simulations (moire/perspective/glare/downscale/
    # partial-crop) vs. 66 locally-generated unrelated images across 11
    # families -- see scripts/diagnostics/calibrate_image_threshold.py). Never guessed.
    # Calibrated against the FINAL image index (after the M7.4b section 4
    # black-thumbnail/smask extraction fix and a clean VLM re-enrichment --
    # an earlier calibration pass run while those were still in flight gave
    # a much weaker 0.56/0.78 and was discarded as invalid).
    #
    # image_min_score (reject below): in-domain recall@3 = 95.8%, holding
    # out-of-domain rejection at 80.3% -- a real improvement on the interim
    # run (25-42%) once the index itself was correct.
    image_min_score: float = 0.64
    # image_review_score (confident match above this, "Meilleure
    # correspondance" eligible): the highest point where out-of-domain
    # rejection reaches 100% in the sweep. Between image_min_score and this
    # value, a result is shown as "Correspondances possibles -- a
    # verifier" rather than either a confident match or an outright
    # rejection.
    image_review_score: float = 0.76

    agent_max_tool_calls: int = 4
    agent_timeout_seconds: float = 90.0

    media_dir: Path = Path("data/media")
    pdf_path: Path = Path("data/pdf/document.pdf")
    models_dir: Path = Path("models")

    @model_validator(mode="after")
    def _guard_openrouter_key(self) -> "Settings":
        if self.llm_provider == "openrouter" and not self.openrouter_api_key:
            raise ValueError(
                "LLM_PROVIDER=openrouter requires OPENROUTER_API_KEY to be set "
                "(get one at https://openrouter.ai/keys)."
            )
        return self


def detect_env_issues(env_path: Path = Path(".env")) -> list[str]:
    """M8 section 2.3: catch .env mistakes pydantic-settings swallows
    silently (it keeps only the LAST occurrence of a duplicate key, with
    no warning) -- duplicate keys (e.g. OPENROUTER_API_KEY defined twice,
    the last one empty) and an empty OpenRouter key while
    LLM_PROVIDER=openrouter. Returns French warning strings for display
    in the UI sidebar; never includes the key value itself."""
    if not env_path.is_file():
        return []
    seen: dict[str, int] = {}
    provider = None
    openrouter_key_empty = True
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        seen[key] = seen.get(key, 0) + 1
        if key == "LLM_PROVIDER":
            provider = value.strip()
        elif key == "OPENROUTER_API_KEY" and value.strip():
            openrouter_key_empty = False

    issues: list[str] = []
    duplicates = sorted(k for k, n in seen.items() if n > 1)
    if duplicates:
        issues.append(
            "Clés dupliquées dans .env (seule la dernière valeur est utilisée, "
            "sans avertissement) : " + ", ".join(duplicates)
        )
    if provider == "openrouter" and openrouter_key_empty:
        issues.append(
            "LLM_PROVIDER=openrouter mais OPENROUTER_API_KEY est vide ou absente."
        )
    return issues


@lru_cache
def get_settings() -> Settings:
    return Settings()
