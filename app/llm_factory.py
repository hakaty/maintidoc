import openai
from langchain_core.language_models import BaseChatModel
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

from app.config import Settings, get_settings

# Chat model clients are cheap but not free to build, and re-creating one per
# question discards nothing on the Ollama side -- but on the demo/UI path we
# want ONE client per (provider, model, generation params) for the lifetime
# of the process, both to avoid rebuilding httpx connection pools per call and
# so every call shares the same `keep_alive` setting consistently.
_client_cache: dict[tuple, BaseChatModel] = {}


def _build_ollama(model: str, settings: Settings, **kwargs: object) -> ChatOllama:
    kwargs.setdefault("keep_alive", settings.ollama_keep_alive)
    return ChatOllama(base_url=settings.ollama_base_url, model=model, **kwargs)


def _build_openrouter(model: str, settings: Settings, **kwargs: object) -> ChatOpenAI:
    # settings.openrouter_api_key is guaranteed non-empty here: Settings refuses
    # to construct with llm_provider="openrouter" and no key (see app/config.py).
    return ChatOpenAI(
        base_url=settings.openrouter_base_url,
        api_key=settings.openrouter_api_key,
        model=model,
        **kwargs,
    )


def get_llm(
    settings: Settings | None = None,
    *,
    temperature: float | None = None,
    num_predict: int | None = None,
    num_ctx: int | None = None,
    reuse_client: bool = True,
) -> BaseChatModel:
    settings = settings or get_settings()
    if settings.llm_provider == "ollama":
        key = (
            "ollama",
            settings.ollama_llm_model,
            settings.ollama_base_url,
            settings.ollama_keep_alive,
            temperature,
            num_predict,
            num_ctx,
        )
        if not reuse_client or key not in _client_cache:
            kwargs: dict[str, object] = {}
            if temperature is not None:
                kwargs["temperature"] = temperature
            if num_predict is not None:
                kwargs["num_predict"] = num_predict
            if num_ctx is not None:
                kwargs["num_ctx"] = num_ctx
            model = _build_ollama(settings.ollama_llm_model, settings, **kwargs)
            if not reuse_client:
                return model
            _client_cache[key] = model
        return _client_cache[key]

    key = (
        "openrouter",
        settings.openrouter_llm_model,
        settings.openrouter_base_url,
        temperature,
        num_predict,
    )
    if not reuse_client or key not in _client_cache:
        kwargs = {}
        if temperature is not None:
            kwargs["temperature"] = temperature
        if num_predict is not None:
            kwargs["max_tokens"] = num_predict
        model = _build_openrouter(settings.openrouter_llm_model, settings, **kwargs)
        if not reuse_client:
            return model
        _client_cache[key] = model
    return _client_cache[key]


def get_vlm(settings: Settings | None = None) -> BaseChatModel:
    settings = settings or get_settings()
    if settings.llm_provider == "ollama":
        return _build_ollama(settings.ollama_vlm_model, settings)
    return _build_openrouter(settings.openrouter_vlm_model, settings)


def openrouter_error_message(exc: Exception, settings: Settings) -> str | None:
    """M8 section 2.2: `langchain_openai.ChatOpenAI` (used for the
    OpenRouter path) raises `openai` SDK exceptions directly -- these used
    to crash the app (only `httpx.HTTPError` was caught). Maps the common
    ones to a clear French message; never includes the API key. Returns
    None if `exc` isn't one of these (caller should re-raise/handle it
    another way)."""
    if not isinstance(exc, openai.APIError):
        return None
    if isinstance(exc, openai.NotFoundError):
        return (
            f"Modèle OpenRouter introuvable : {settings.openrouter_llm_model} -- "
            "mettez à jour OPENROUTER_LLM_MODEL dans .env."
        )
    if isinstance(exc, openai.AuthenticationError):
        return "Clé OpenRouter invalide."
    if isinstance(exc, openai.RateLimitError):
        return "Trop de requêtes, réessayez dans un instant."
    if isinstance(exc, openai.PermissionDeniedError):
        return "Crédit OpenRouter épuisé."
    # 402 Payment Required has no dedicated openai-SDK subclass -- it
    # surfaces as a generic APIStatusError with that status code.
    status_code = getattr(exc, "status_code", None)
    if status_code == 402:
        return "Crédit OpenRouter épuisé."
    return f"Erreur OpenRouter : {exc}"
