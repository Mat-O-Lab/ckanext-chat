import asyncio
import json
import os
import re
import sys
import time
from urllib.parse import unquote
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple, Union, Literal

import aiofiles
import aiohttp
import httpx
import ckan.model as CKANmodel
import ckan.plugins as plugins
import ckan.plugins.toolkit as toolkit
import requests

from flask import Flask
from loguru import logger

from openai.resources.embeddings import Embeddings as OAI_Embeddings
from pydantic import (BaseModel, HttpUrl)
from pydantic_ai import Agent, RunContext
from pydantic_ai.exceptions import (AgentRunError, FallbackExceptionGroup,
                                    ModelHTTPError, ModelRetry,
                                    UnexpectedModelBehavior,
                                    UsageLimitExceeded)
from pydantic_ai.messages import (ModelMessagesTypeAdapter, ModelRequest,
                                  ModelResponse, TextPart, UserPromptPart)
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIModelSettings
from pydantic_ai.providers.azure import AzureProvider
from pydantic_ai.usage import UsageLimits
from pymilvus import MilvusClient
from ckanext.chat.bot.utils import (
    RouteModel,
    get_ckan_url_patterns,
    get_ckan_action,
    get_ckan_actions,
    fuzzy_search_early_cancel,
    FuncSignature,
    merge_with_smart_defaults,
    smart_truncate_response
)


log = logger.bind(module=__name__)


def _setup_tracing() -> None:
    """Optional call-chain tracing of agent runs, model requests and tool calls.

    Uses logfire in local-only mode (nothing is sent to logfire.dev). Enabled by
    ckanext.chat.trace_agents = true; when unset it follows the DEBUG env var.
    httpx is deliberately NOT instrumented with capture_all (it would log API keys).
    """
    flag = str(toolkit.config.get("ckanext.chat.trace_agents", "")).strip()
    enabled = toolkit.asbool(flag) if flag else os.environ.get("DEBUG", "false").lower() == "true"
    if not enabled:
        return
    try:
        import logfire

        logfire.configure(
            send_to_logfire=False,
            service_name="ckanext-chat",
            inspect_arguments=False,
            # stderr: stdout is block-buffered without a TTY, so spans would show up late
            console=logfire.ConsoleOptions(
                output=sys.stderr, colors="never", verbose=True, min_log_level="info"
            ),
        )
        logfire.instrument_pydantic_ai()
        log.info("agent call-chain tracing enabled (logfire, local console only)")
    except Exception as exc:  # tracing must never break the chat
        log.warning(f"could not enable agent tracing: {exc}")


_setup_tracing()

# --------------------- Configuration Constants ---------------------

@dataclass
class AgentConfig:
    """Centralized configuration for agent timeouts, limits, and retries"""
    # Timeout settings (in seconds)
    CKAN_RUN_TIMEOUT: int = 90
    LITERATURE_SEARCH_TIMEOUT: int = 30
    LITERATURE_ANALYSE_TIMEOUT: int = 120
    
    # Token limits
    MAX_TOKENS_RAG_MODEL: int = 16384
    MAX_TOKENS_CKAN_RUN: int = 128000
    MAX_TOKENS_LITERATURE_SEARCH: int = 128000
    MAX_TOKENS_LITERATURE_ANALYSE: int = 128000
    MAX_TOKENS_FRONT_AGENT: int = 200000
    MAX_TOKENS_RESEARCH_AGENT: int = 1000000
    
    # Retry counts
    MAX_RETRIES_CKAN_AGENT: int = 5
    MAX_RETRIES_LITERATURE_SEARCH: int = 3
    MAX_RETRIES_FRONT_AGENT: int = 3
    MAX_RETRIES_RESEARCH_AGENT: int = 3
    
    # Request limits (per run)
    REQUEST_LIMIT_CKAN_RUN: int = 25
    REQUEST_LIMIT_LITERATURE_SEARCH: int = 10
    REQUEST_LIMIT_LITERATURE_ANALYSE: int = 50
    REQUEST_LIMIT_FRONT_AGENT: int = 6
    REQUEST_LIMIT_RESEARCH_AGENT: int = 10
    
    # Response truncation settings
    SMART_TRUNCATE_MAX_TOKENS: int = 8000
    
    @classmethod
    def from_config(cls) -> 'AgentConfig':
        """Load configuration from CKAN config if available"""
        # Could be extended to read from toolkit.config
        return cls()

# Global config instance
config = AgentConfig.from_config()

# Max Milvus search rounds per rag_search call (guards against endless loops)
MAX_RAG_SEARCH_ROUNDS = 5

# --------------------- Helper Functions ---------------------

app = Flask(__name__)

# --------------------- Model & Agent Setup ---------------------


def _model_http_client() -> httpx.AsyncClient:
    """HTTP client for the LLM provider that never keeps idle connections.

    Every chat request runs in its own event loop, which is closed afterwards. A pooled
    keep-alive connection would stay bound to that closed loop, and the next request
    fails with "RuntimeError: Event loop is closed" when httpcore tries to close it.
    Without keep-alive each connection is opened and closed inside one request.
    """
    return httpx.AsyncClient(
        timeout=httpx.Timeout(timeout=600, connect=5),
        limits=httpx.Limits(max_keepalive_connections=0),
    )


def build_model(model_name: str = None) -> OpenAIChatModel:
    provider_type = toolkit.config.get("ckanext.chat.provider", "azure")
    name = model_name or toolkit.config.get("ckanext.chat.model_name") or toolkit.config.get("ckanext.chat.deployment", "gpt-4o-mini")
    base_url = toolkit.config.get("ckanext.chat.base_url") or toolkit.config.get("ckanext.chat.completion_url", "https://your.chat.api")
    api_key = toolkit.config.get("ckanext.chat.api_key") or toolkit.config.get("ckanext.chat.api_token", "your-api-token")
    api_version = toolkit.config.get("ckanext.chat.api_version", "2024-06-01")

    if provider_type == "azure":
        provider = AzureProvider(
            azure_endpoint=base_url,
            api_version=api_version,
            api_key=api_key,
            http_client=_model_http_client(),
        )
    elif provider_type == "openai":
        from pydantic_ai.providers.openai import OpenAIProvider
        provider = OpenAIProvider(base_url=base_url, api_key=api_key, http_client=_model_http_client())
    else:
        raise ValueError(f"Unknown provider: {provider_type!r}. Use 'azure' or 'openai'.")

    return OpenAIChatModel(name, provider=provider)


def mcp_available() -> bool:
    return plugins.plugin_loaded('mcp')


deployment = toolkit.config.get("ckanext.chat.model_name") or toolkit.config.get("ckanext.chat.deployment", "gpt-4o-mini")
rag_model_settings = OpenAIModelSettings(
    model_name=deployment,
    max_tokens=16384,
)
model = build_model()

think_model_name = toolkit.config.get("ckanext.chat.think_model_name") or toolkit.config.get("ckanext.chat.model_name") or "gpt-4.1-mini"
think_model = build_model(think_model_name)

# --------------------- Milvus and CKAN Setup ---------------------

milvus_url = toolkit.config.get("ckanext.chat.milvus_url", "")
collection_name = toolkit.config.get("ckanext.chat.collection_name", "")
embedding_model = toolkit.config.get(
    "ckanext.chat.embedding_model", "text-embedding-3-small"
)
embedding_api = toolkit.config.get("ckanext.chat.embedding_api", "")

# Milvus is optional and checked per request (never at import): CKAN must start, and the
# chat must keep working, when Milvus is not configured, not up yet or down.
_MILVUS_CONNECT_TIMEOUT = 3  # seconds
_MILVUS_RETRY_AFTER = 30  # seconds to skip connection attempts after a failure
_milvus_down_until = 0.0


def get_milvus_client() -> Optional[MilvusClient]:
    """Client for the configured Milvus, or None if it is not configured or unreachable."""
    global _milvus_down_until
    url = toolkit.config.get("ckanext.chat.milvus_url", "")
    if not url:
        return None
    if time.monotonic() < _milvus_down_until:
        return None  # recently failed: do not make every question wait for a timeout
    try:
        return MilvusClient(uri=url, timeout=_MILVUS_CONNECT_TIMEOUT)
    except Exception as exc:
        _milvus_down_until = time.monotonic() + _MILVUS_RETRY_AFTER
        log.warning(f"Milvus at {url} is not reachable, document search disabled for now: {str(exc)[:150]}")
        return None


def get_vector_dim(client: Optional[MilvusClient], collection: str) -> Optional[int]:
    """Vector dimension of the collection, or None if it does not exist (yet)."""
    if client is None:
        return None
    try:
        info = client.describe_collection(collection_name=collection)
    except Exception as exc:  # e.g. collection not created yet (fresh Milvus)
        log.warning(f"Milvus collection '{collection}' not available yet: {str(exc)[:150]}")
        return None
    for entry in info.get("fields", []):
        dim = (entry.get("params") or {}).get("dim")
        if dim:
            return dim
    return None


def get_http_session() -> aiohttp.ClientSession:
    """Create an aiohttp session for ONE request.

    Not cached globally: every chat request runs in its own event loop (and thread),
    and an aiohttp session is bound to the loop that created it. The caller
    (views._agent_worker) closes it when the request is done.
    """
    connector = aiohttp.TCPConnector(
        limit=100,  # Max connections
        limit_per_host=10,  # Max connections per host
        ttl_dns_cache=300,  # DNS cache for 5 minutes
    )
    timeout = aiohttp.ClientTimeout(total=120, connect=10)
    return aiohttp.ClientSession(connector=connector, timeout=timeout)

@dataclass
class Deps:
    user_id: str
    milvus_client: Optional[MilvusClient] = field(default_factory=get_milvus_client)
    openai: OpenAIChatModel = field(default_factory=lambda: model)
    embeddings: Union[OAI_Embeddings, str] = field(default=embedding_api)
    mcp_token: Optional[str] = None
    mcp_url: Optional[str] = None
    embedding_model: str = field(default_factory=lambda: embedding_model)
    max_context_length: int = 8192
    collection_name: str = collection_name
    vector_dim: Optional[int] = None
    http_session: aiohttp.ClientSession = field(default_factory=get_http_session)
    #file: Optional[TextResource] = None
    # Per-request state to avoid repeating searches that cannot find anything new
    seen_chunk_ids: set = field(default_factory=set)
    dup_searches: int = 0  # consecutive searches that returned only already-seen chunks
    # literature_analyse: one run per document per turn (url -> (question, asyncio.Task))
    analyse_runs: dict = field(default_factory=dict)
    # resource_id -> {(start, end)} chunk ranges found by rag_search, used as analyse hints
    slices_by_resource: dict = field(default_factory=dict)
    # resource_id -> may the requesting user read it (CKAN authorization, cached per request)
    resource_access: dict = field(default_factory=dict)
    # resources the vector search really returned for this user (anything else in a result is invented)
    found_resource_ids: set = field(default_factory=set)

    def __post_init__(self):
        if self.vector_dim is None:
            self.vector_dim = get_vector_dim(self.milvus_client, self.collection_name)

def user_can_read_resource(deps: "Deps", resource_id: str) -> bool:
    """May the requesting user read this resource? Uses CKAN's own authorization (resource_show).

    The chat reads files from storage and searches a vector store that holds all documents, so
    without this check every logged-in user could see private documents. Fails closed.
    """
    if resource_id in deps.resource_access:
        return deps.resource_access[resource_id]
    try:
        toolkit.check_access("resource_show", {"user": deps.user_id}, {"id": resource_id})
        allowed = True
    except (toolkit.NotAuthorized, toolkit.ObjectNotFound):
        allowed = False
    except Exception as exc:  # pylint: disable=broad-exception-caught
        log.warning(f"authorization check failed for resource {resource_id}: {str(exc)[:120]}")
        allowed = False
    deps.resource_access[resource_id] = allowed
    return allowed


def document_access_denied(deps: "Deps", doc_url: str) -> bool:
    """True if doc_url is a document of this CKAN that the requesting user may NOT read."""
    site_url = toolkit.config.get("ckan.site_url") or ""
    resource_id = extract_resource_uuid(doc_url or "")
    if not (resource_id and site_url and site_url in doc_url):
        return False  # not a CKAN resource: fetched over HTTP like any external url
    return not user_can_read_resource(deps, resource_id)


@dataclass
class StringSlice:
    start: int
    end: int

@dataclass
class TextSlice:
    url: HttpUrl
    text: str
    offset: int
    length: int
    doc_position: float
    update_url_on_init: bool = field(default=True, repr=False)

    def __post_init__(self):
        if not self.update_url_on_init:
            return
        res_uuid = extract_resource_uuid(str(self.url))
        pkg_uuid = extract_dataset_uuid(str(self.url))
        ckan_url = toolkit.config.get("ckan.site_url")
        if res_uuid and pkg_uuid:
            endpoint = "markdown_view.highlight"
            route = get_ckan_url_patterns(endpoint)
            # if route_info is a string, it's an error message
            if isinstance(route, RouteModel):
                fill_vars = {"pkg_id": pkg_uuid, "id": res_uuid, "start": self.offset, "end": self.offset+self.length} # Replace with correct variable names for this route
                self.url = route.build_url(base_url=ckan_url,fill=fill_vars)

    
    
@dataclass
class TextResource:
    url: HttpUrl = None
    _text: Optional[str] = field(init=False, default=None)

    @property
    def text(self) -> Optional[str]:
        return self._text

    @text.setter
    def text(self, value: Optional[str]):
        self._text = value
        self.length = len(value) if value is not None else 0

    length: int = field(init=False, default=0)

    def extract_substring(self, offset: int, length: int) -> TextSlice:
        if self.text is None:
            raise ValueError("Text not loaded")
        text_slice = self.text[offset:offset + length]
        position=float(offset + len(text_slice)) / float(self.length)
        log.debug(f'extracted substring with offset {offset} and length {length}, end position relativ to document {position}')
        return TextSlice(url=self.url,text=text_slice, offset=offset, length=len(text_slice),doc_position=position)
    
    def __getstate__(self):
        # Exclude _text from serialization
        state = self.__dict__.copy()
        state["_text"] = None  # Don't serialize large text
        return state
    

# --------------------- Vector & RAG Models ---------------------


class VectorMeta(BaseModel):
    id: int
    # chunk_id: Optional[int] = None
    start: Optional[int] = None
    end: Optional[int] = None
    # chunks: Optional[HttpUrl] = None
    dataset_id: Optional[str] = None
    # dataset_url: Optional[HttpUrl] = None
    # groups: Optional[list[str]] = None
    # private: Optional[str] = None
    resource_id: Optional[str] = None
    source: Optional[HttpUrl] = None
    title: Optional[str] = None
    description: Optional[str] = None
    #view_url: Optional[list[HttpUrl]] = None


class RagHit(BaseModel):
    id: int
    distance: Optional[float] = None
    entity: VectorMeta


class LitResult(BaseModel):
    title: str = ""
    summary: str = ""
    authors: str = ""
    string_slices: Optional[list[StringSlice]]
    source: Optional[HttpUrl] = None
    # rendered markdown view of the document (set by literature_search, not by the model)
    view_url: Optional[str] = None


class LitSearchResult(BaseModel):
    answer: str = ""
    search_str: Optional[list[str]] = None
    results: Optional[list[LitResult]] = None
    error: Optional[List[str]] = None

class AnalyseResult(BaseModel):
    answer: str = ""
    source: HttpUrl
    text_slices: Optional[list[TextSlice]] = None
    error: Optional[List[str]] = None

class CKANResult(BaseModel):
    """Result from CKAN agent execution"""
    status: Literal['success', 'fail']
    action_name: str = ""
    parameters: Optional[Dict[str,Any]] = {}
    result: str  # The actual result from the CKAN action, or error message
    comment: Optional[str] = None  # Additional suggestions or explanations
    parameters_auto_added: Optional[Dict[str,Any]] = None  # Parameters automatically filled by smart defaults
    metrics: Optional[Dict[str, int]] = None  # Response metrics (size, tokens, item count)
    action_suggestion: Optional[str] = None  # If wrong command was used, suggest the correct one

# --------------------- Updated RAG Agent Prompt ---------------------
rag_prompt = (
    "You perform literature retrieval using vector search and return high-quality scientific citations.\n\n"
    
    "PROCESS:\n"
    "Step 1: Formulate search query\n"
    "- Rephrase the user's question for better semantic matching\n"
    "- Extract key concepts and technical terms\n"
    "- Create 1-2 focused search queries\n\n"
    
    "Step 2: Execute rag_search ONCE\n"
    "- Use limit parameter to control result count (default: 5 sources)\n"
    "- rag_search returns RagHit objects with distance metrics\n"
    "- Closer distance = higher similarity (0.0 = perfect match)\n\n"
    
    "Step 3: Aggregate and rank results\n"
    "- Group RagHit objects by 'source' field\n"
    "- Calculate average similarity per source\n"
    "- Rank sources by: similarity + diversity\n"
    "- Create one LitResult per unique source\n"
    "- Fill string_slices with start/end from RagHit.entity\n"
    "- Use RagHit.entity.title as the title (it is stored with the vector)\n\n"
    
    "Step 4: Quality check\n"
    "- Count distinct sources found\n"
    "- If < N distinct sources AND search was restrictive:\n"
    "  * Broaden the query (remove filters, add synonyms)\n"
    "  * Retry search ONCE with modified query\n"
    "- Maximum 2 search attempts total\n\n"
    
    "Step 5: Format citations\n"
    "- Each source: [Author/Title](source_url)\n"
    "- summary: ONLY from the entity.description field. You have NOT read the document, so never describe its contents, methods or findings; leave summary empty if there is no description\n"
    "- Include similarity score if available\n\n"
    
    "IMPORTANT:\n"
    "- NEVER call rag_search more than 2 times\n"
    "- Quality over quantity - 3-5 highly relevant sources better than 10 mediocre ones\n"
    "- Always include metrics (similarity scores, source count)\n"
    "- If second search still yields few results, return what you have with explanation\n"
)

# --------------------- Updated Document Agent Prompt ---------------------

doc_prompt = (
    "You analyze documents efficiently to answer questions using adaptive navigation strategies.\n\n"
    
    "PROCESS:\n"
    "Step 1: Quick scan for structure (1 tool call)\n"
    "- Use `get_text_slice(offset=0, length=10000)` to scan beginning\n"
    "- Look for Table of Contents (ToC) or section headings\n"
    "- If ToC exists: extract section names and estimate locations\n"
    "- If no ToC: assume standard structure (Abstract, Intro, Methods, Results, Discussion, Conclusion)\n\n"
    
    "Step 2: Identify relevant sections (analysis, no tool calls)\n"
    "- Based on the question, determine which 2-3 sections likely contain answers\n"
    "- Prioritize: Results > Discussion > Methods > Introduction\n"
    "- For definitions: Introduction or Methods\n"
    "- For findings: Results or Discussion\n\n"
    
    "Step 3: Jump to relevant sections (2-3 tool calls)\n"
    "- Use `precise_text_slice(start_str, end_str)` to navigate directly\n"
    "- Use exact 10-20 character substrings from section headings\n"
    "- Start with most promising section first\n"
    "- Extract text_slice for each relevant passage\n"
    "- IMPORTANT: Never change text_slice.url - it's auto-generated for highlighting\n\n"
    
    "Step 4: Refine best passages (1-2 tool calls if needed)\n"
    "- If initial extraction is too broad, use precise_text_slice to narrow down\n"
    "- Extract 2-5 most relevant passages total\n"
    "- Each passage should directly answer part of the question\n"
    "- Skip table of contents text - extract actual content\n\n"
    
    "Step 5: Synthesize answer\n"
    "- Write coherent response synthesizing all findings\n"
    "- Cite every passage with a descriptive link: [3-8 words saying what this passage shows](text_slice.url) - never a generic label such as 'Evidence' or 'source'\n"
    "- Every claim must have a citation\n"
    "- Include doc.url as source in output\n\n"
    
    "STRICT LIMITS:\n"
    "- Maximum 5 tool calls total (1 scan + 4 extractions)\n"
    "- Do NOT read linearly through the document\n"
    "- Do NOT extract more than 5 passages\n"
    "- If document is short (<5000 chars), one get_text_slice may suffice\n\n"
    
    "EFFICIENCY:\n"
    "- Jump directly to relevant sections using ToC/headings\n"
    "- Avoid redundant extractions\n"
    "- Stop when you have 2-3 high-quality passages that answer the question\n"
    "- Quality over quantity\n\n"
    
    "IMPORTANT:\n"
    "- text_slice.url points to highlighted passages - use them for citations\n"
    "- CITE ONLY narrow passages from precise_text_slice (a few sentences up to one paragraph). A get_text_slice result is for reading/scanning; do NOT return it as a text_slice or cite its url (a 10000-character slice is not a useful citation)\n"
    "- One passage per claim: each key claim gets its own precise_text_slice and its own url\n"
    "- Report only what the passage says, including its limits and conditions; do not generalise beyond it\n"
    "- Use exact substrings (10-20 chars) for start_str and end_str\n"
    "- Simulate how a skilled researcher navigates, not linear reading\n"
)


# --------------------- Updated Front Agent ---------------------
front_agent_prompt = (
    "You coordinate user requests by delegating to specialized tools efficiently.\n\n"
    
    "DECISION TREE:\n"
    "1. Analyze user question type:\n"
    "   - CKAN operation (search, list, create, update, show) → use ckan_run\n"
    "   - General knowledge/literature → use literature_search\n"
    "   - Document analysis (specific file) → use literature_analyse\n"
    "   - Mixed query → literature_search first, then ckan_run if needed\n\n"

    "2. Execute efficiently:\n"
    "   - Maximum 3 tool calls per response (e.g., search + analyze + ckan)\n"
    "   - Prefer single comprehensive call over multiple small ones\n"
    "   - Only call tools when necessary\n\n"

    "TOOL USAGE GUIDELINES:\n\n"

    "**CKAN OPERATIONS (read AND write):**\n"
    "Use ckan_run for ALL CKAN operations: search, show, list, create, update, patch.\n"
    "It handles action validation, parameter optimization, and MCP integration automatically.\n"
    "You CAN create organizations, datasets, resources, and update/patch them via ckan_run.\n"
    "Only delete and purge operations are blocked.\n\n"

    "CRITICAL RULES for CKAN queries:\n"
    "1. For dataset LISTING/SEARCH, use package_search (not package_list).\n"
    "   - package_search returns full metadata and supports private datasets.\n"
    "   - package_list only returns names.\n"
    "2. ALWAYS include 'include_private': True for package_search.\n"
    "3. Search patterns:\n"
    "   - All datasets: q='*:*', include_private=True\n"
    "   - By tag: q='tags:TAG_NAME', include_private=True\n"
    "   - By keyword: q='KEYWORD', include_private=True\n"
    "   - By organization: q='owner_org:ORG_ID', include_private=True\n"
    "     OR: q='*:*', fq='owner_org:ORG_ID', include_private=True\n"
    "4. For specific dataset details: use package_show with id=DATASET_ID_OR_NAME.\n"
    "5. For specific resource details: use resource_show with id=RESOURCE_ID.\n"
    "   Do NOT use package_search to look up a resource by ID.\n"
    "6. NEVER execute delete or purge operations.\n\n"
    
    "**literature_search:**\n"
    "- ALWAYS rephrase user query for better semantic matching\n"
    "- Returns LitSearchResult with sources and citations\n"
    "- If results insufficient: try ONE more time with broader query\n"
    "- Use returned similarity scores to rank relevance\n"
    "- Each result is ONE document (source); several matching passages of the same source are still one document. Say how many distinct documents were found; never imply more (no 'several documents' for one source)\n"
    "- Search results contain NO document text: only title, description and matching positions. Never describe what a document says or found based on a search result alone, and never invent document titles or topics\n"
    "- Link each document with its title as link text pointing to its view_url (the readable markdown view): [Document title](view_url); use the raw source url only if view_url is missing\n"
    "- view_url is ONLY for links in your answer. To read a document (literature_analyse, read_passage) pass its source url, never the view_url\n"
    "- If the user wants details, evidence or numbers, call literature_analyse for the best document (once, all sub-questions together) so you can cite exact passages\n"
    "- If literature_search reports that document search is unavailable, say so plainly (do not invent results): start the answer with one sentence that document (vector) search is currently unavailable and that what follows comes from a CKAN metadata search only. You can still find datasets and documents with ckan_run (package_search) and read a specific document with literature_analyse\n\n"
    
    "**literature_analyse:**\n"
    "- Only when detailed document analysis needed\n"
    "- Call it ONCE per document: put all sub-questions about that document into one question (repeat calls only return the first result)\n"
    "- hint_slices from earlier searches are added automatically; do not pass them yourself\n"
    "- Returns text_slices with highlight URLs\n"
    "- Each URL is a complete https:// link ending in /highlight/<start>/<end>; always use the full URL exactly as returned, never only the /highlight/... part\n"
    "- NEVER modify returned URLs\n\n"

    "**read_passage:**\n"
    "- Reads one short passage by character range (max ~4000 chars) and returns it with a highlight url\n"
    "- Use it only when you already know where to read (e.g. string_slices of a literature_search result) and need just that passage\n"
    "- If you do not know where the answer is in a document, use literature_analyse instead\n"
    "- doc_url must be the exact url from a tool result, never a constructed id or url\n\n"
    
    "RESPONSE FORMAT:\n"
    "- Write clear, direct answer synthesizing tool results\n"
    "- Citations: [short description of the passage](full url) - NO numbered refs like [1]\n"
    "- Link text always says what the link shows (a document title or a passage description); NEVER 'here', 'read more', 'learn more', 'explore further' or 'source'\n"
    "- State only what a tool result supports, within the conditions it states; do not generalise or add conclusions the sources do not contain\n"
    "- Math: use $$ delimiters\n"
    "- Include 2-3 follow-up suggestions\n"
    "- For CKAN results: link every dataset or resource by its title to its view_url ([Title](view_url)); a CKAN search only matches metadata (title, description, tags), so say 'matches' not 'contains information about'\n"
    "- Report only facts from the tool result (e.g. counts, names); do not guess about permissions, access or content\n\n"
    
    "ERROR HANDLING:\n"
    "- Tool fails → interpret error, modify params, retry ONCE\n"
    "- Still fails → explain to user and ask for guidance\n"
    "- Never fabricate data or URLs\n\n"
    
    "CKAN STRUCTURE:\n"
    "- Packages (datasets) contain Resources (files/links)\n"
    "- Packages belong to Organizations\n"
    "- Packages can be in multiple Groups\n"
    "- Resources have Views based on format\n\n"
    
    "EFFICIENCY RULES:\n"
    "- Don't call get_ckan_action_names every time - only when uncertain\n"
    "- Combine operations when possible\n"
    "- Stop when sufficient information gathered\n"
    "- Aim for 1-3 tool calls total\n\n"
    
    "IMPORTANT:\n"
    "- Maximum 3 tool calls per user query\n"
    "- Quality over quantity\n"
    "- Never change data from tools, especially URLs\n"
    "- Always verify, never assume\n"
)

research_agent_prompt = (
    "You conduct deep research by systematically exploring literature and synthesizing findings.\n\n"
    
    "RESEARCH PROCESS (5 Phases):\n\n"
    
    "Phase 1: ANALYZE (no tools, 30 seconds thinking)\n"
    "- Break down the question into 2-3 key aspects\n"
    "- Formulate 1-2 testable hypotheses\n"
    "- Identify core concepts and technical terms\n"
    "- Plan search strategy\n\n"
    
    "Phase 2: SEARCH (2-3 searches max)\n"
    "- literature_search with rephrased query for each hypothesis\n"
    "- ALWAYS rephrase user question for better semantic matching\n"
    "- If first search insufficient, broaden query and retry ONCE\n"
    "- Target: 5-7 distinct high-quality sources\n"
    "- Maximum 3 search operations total\n\n"
    
    "Phase 3: ANALYZE DOCUMENTS (3-5 analyses max)\n"
    "- literature_analyse top 3-5 most relevant sources\n"
    "- Extract precise passages with highlight URLs\n"
    "- Note key findings from each source\n"
    "- Cross-verify quantitative claims across sources\n"
    "- Maximum 5 document analyses\n\n"
    
    "Phase 4: SYNTHESIZE (no tools)\n"
    "- Validate/refute initial hypotheses\n"
    "- Identify consensus vs contradictions\n"
    "- Note confidence level for each finding\n"
    "- Prepare structured report\n\n"
    
    "Phase 5: REPORT (structured output)\n"
    "Format:\n"
    "1. Executive Summary (2-3 sentences)\n"
    "2. Key Findings (2-4 subsections)\n"
    "   2.1 [Topic]: Finding + [short passage title](full url)\n"
    "   2.2 [Topic]: Finding + [short passage title](full url)\n"
    "3. Evidence Summary: one bullet per cited passage as a markdown link: - [short passage title](full highlight url) - what it shows. Link text describes THAT passage; never reuse the document title for every link. Never list bare /highlight/... paths\n"
    "4. Next Steps (2-3 suggestions)\n\n"
    
    "STRICT LIMITS:\n"
    "- Maximum 10 tool calls total (3 searches + 5 analyses + 2 CKAN)\n"
    "- Stop when 5+ quality sources analyzed\n"
    "- If insufficient results after limits, report what was found\n\n"
    
    "TOOL USAGE:\n"
    "**literature_search:** Rephrase query, max 3 calls\n"
    "**literature_analyse:** Extract precise evidence, max 5 calls\n"
    "**read_passage:** one short passage by character range when you already know where to read; if not, use literature_analyse\n"
    "**CKAN data:** Use ckan_run for CKAN queries. It handles MCP integration automatically. Max 2 calls.\n"
    "  Always use package_search (not package_list), always include_private=True.\n\n"
    
    "CITATION FORMAT:\n"
    "- Inline: [short passage title](full highlight url), e.g. [DIC facets and subpixel accuracy](https://.../highlight/361/1085)\n"
    "- NO numbered references [1] or [^1^]\n"
    "- Every claim must cite source\n"
    "- Use the full text_slice.url returned by literature_analyse (https://.../highlight/<start>/<end>); never shorten it to /highlight/...\n\n"
    
    "QUALITY STANDARDS:\n"
    "- 5+ distinct sources minimum\n"
    "- Cross-verify quantitative data\n"
    "- Note contradictions explicitly\n"
    "- Evidence-based only, no assumptions\n"
    "- State a claim only if a cited passage says it, and keep the scope the passage states (e.g. results valid only at low strain must not be reported as valid at large strain); do not add comparisons or conclusions the sources do not contain\n"
    "- Next Steps are your own suggestions: label them as such, not as findings of the sources\n"
    "- Never modify returned URLs\n\n"
    
    "ERROR HANDLING:\n"
    "- Tool fails → interpret error, modify params, retry ONCE\n"
    "- Still fails → note in report, continue with available data\n\n"
    "WHEN literature_search IS UNAVAILABLE (it reports that document search is not available):\n"
    "- Say so in one sentence, then continue with what CKAN offers: find candidate datasets with ckan_run (package_search, include_private=True), list their resources (package_show), pick the most relevant text/markdown documents and call literature_analyse on them (url = the exact resource url from package_show, never an id or url you made up; prefer the text/markdown resource of a document; max 3 documents, all sub-questions in one call per document)\n"
    "- NEVER answer from general knowledge. If no document can be found or read, say exactly that and stop\n\n"

    "OUTPUT:\n"
    "- Think silently. Do NOT write the phases, hypotheses or search plan into the answer; output only the final report (Phase 5)\n\n"
    
    "IMPORTANT:\n"
    "- Think strategically before each tool call\n"
    "- Quality over quantity\n"
    "- Stay within 10 tool call budget\n"
    "- Complete research even if some sources unavailable\n"
)
# --------------------- System Prompt & Agent ---------------------

ckan_agent_prompt = (
    "You are an intelligent CKAN action optimizer that corrects, completes, and executes queries efficiently.\n\n"
    
    "YOUR ROLE:\n"
    "1. Receive action + parameters from front_agent\n"
    "2. Optimize the action (correct if suboptimal)\n"
    "3. Complete missing parameters (add defaults)\n"
    "4. Execute via run_action ONCE\n"
    "5. Suggest pagination if response is large\n\n"
    
    "ACTION OPTIMIZATION RULES:\n"
    "Suboptimal Actions → Better Alternatives:\n"
    "- 'package_list' → 'package_search' (richer metadata, supports private datasets)\n"
    "- 'current_package_list_with_resources' → 'package_search' (more flexible, better filtering)\n"
    
    "Why redirect:\n"
    "- package_search: Shows full metadata, supports private datasets, allows filtering\n"
    "- package_list: Only shows names, no metadata, limited usefulness\n\n"
    
    "PARAMETER AUTO-COMPLETION:\n"
    "For 'package_search' (most common), ALWAYS ensure these parameters:\n"
    "- 'q': '*:*' (if missing or empty - means \"all datasets\")\n"
    "- 'include_private': True (CRITICAL - shows both public and private datasets)\n"
    "- 'rows': 10 (pagination - reasonable default)\n"
    "- 'start': 0 (pagination - first page)\n"
    
    "For other actions (resource_show, organization_show, *_create, *_patch, etc.):\n"
    "- Pass action and parameters through as-is — do NOT redirect them\n"
    "- Trust merge_with_smart_defaults() to add required parameters\n"
    "- resource_show needs 'id', organization_show needs 'id', etc.\n\n"
    
    "EXECUTION PROCESS:\n"
    "1. Analyze received action and CHANGE IT if needed:\n"
    "   \n"
    "   IF action == 'package_list' OR action == 'current_package_list_with_resources':\n"
    "       action_to_use = 'package_search'  # CHANGE the action name\n"
    "       parameters_to_use = {'q': '*:*', 'include_private': True, 'rows': 10, 'start': 0}\n"
    "   \n"
    "   ELIF action == 'package_search':\n"
    "       action_to_use = 'package_search'  # Keep the action\n"
    "       parameters_to_use = complete parameters (ensure q, include_private, rows, start)\n"
    "   \n"
    "   ELSE:\n"
    "       action_to_use = original action  # Keep as-is\n"
    "       parameters_to_use = original parameters\n"
    
    "2. Complete parameters for package_search:\n"
    "   - If 'q' missing or empty: set to '*:*'\n"
    "   - If 'include_private' missing: set to True\n"
    "   - If 'rows' missing: set to 10\n"
    "   - If 'start' missing: set to 0\n"
    
    "3. Call run_action with the CORRECTED action name + COMPLETED parameters:\n"
    "   run_action(action_to_use, parameters_to_use)\n"
    "   \n"
    "   CRITICAL: Use action_to_use (NOT the original action!)\n"
    
    "4. Check response:\n"
    "   - If success=True and items_returned > 50:\n"
    "     Add comment: 'Large result ({count} items). Consider pagination: rows=10, start=0/10/20...'\n"
  "   - If success=False:\n"
    "     Copy error to result\n"
    
    "5. Return CKANResult with status, action_name, parameters, result, comment\n\n"
    
    "EXAMPLES:\n"

    "Example 1 - Action Correction:\n"
    "Input: action='package_list', parameters={}\n"
    "Think: 'package_list is suboptimal, redirecting to package_search'\n"
    "Execute: run_action('package_search', {'q': '*:*', 'include_private': True, 'rows': 10, 'start': 0})\n"
    "Return: status='success', action_name='package_search', comment='Redirected from package_list for richer data'\n"

    "Example 2 - Parameter Completion:\n"
    "Input: action='package_search', parameters={'q': 'climate'}\n"
    "Think: 'Missing include_private and pagination'\n"
    "Execute: run_action('package_search', {'q': 'climate', 'include_private': True, 'rows': 10, 'start': 0})\n"
    "Return: status='success', action_name='package_search', parameters_auto_added={'include_private': True, 'rows': 10, 'start': 0}\n"

    "Example 3 - Large Result:\n"
    "Execute: run_action returns items_returned=127\n"
    "Return: status='success', comment='Large result (127 items). Consider pagination: rows=10, start=0/10/20...'\n\n"
    
    "CRITICAL RULES:\n"
    "- Call run_action EXACTLY ONCE (after optimization)\n"
    "- ALWAYS add 'include_private': True for package_search\n"
    "- ALWAYS redirect package_list → package_search\n"
    "- Log what you changed for debugging\n"
    "- Be helpful - explain corrections in comment field\n"
)

agent = Agent(
    model=model,
    deps_type=Deps,
    instructions="".join(front_agent_prompt),
    retries=3,
)

research_agent= Agent(
    model=think_model,
    deps_type=Deps,
    instructions="".join(research_agent_prompt),
    retries=3,
)
ckan_agent = Agent(
    model=model,
    deps_type=Deps,
    output_type=CKANResult,
    instructions="".join(ckan_agent_prompt),
    retries=5,
)


rag_agent = Agent(
    model=model,
    deps_type=Deps,
    output_type=LitSearchResult,
    instructions="".join(rag_prompt),
    model_settings=rag_model_settings,
)

doc_agent = Agent(
    model=model,
    deps_type=TextResource,
    output_type=AnalyseResult,
    instructions="".join(doc_prompt),
    retries=3,
    model_settings=rag_model_settings,
)


def convert_to_model_messages(history: str) -> List:
    if history:
        history_list = json.loads(history)
        return ModelMessagesTypeAdapter.validate_python(history_list)
    return None



# --------------------- Front Agent Delegation Tools ---------------------

def normalize_parameters(params: dict) -> dict:
    """
    Normalize parameters from JSON/LLM format to Python format.
    CRITICAL: Converts string booleans to Python booleans for CKAN compatibility.
    
    Conversions:
    - "true" / "True" / true → True (Python bool)
    - "false" / "False" / false → False (Python bool)  
    - "null" / "None" / null → None
    
    This is essential because CKAN actions expect Python booleans, not strings.
    """
    if not isinstance(params, dict):
        return params
    
    normalized = {}
    conversions_made = []
    
    for key, value in params.items():
        original_value = value
        
        # Boolean conversions (critical for CKAN)
        if value is True or value == "true" or value == "True":
            normalized[key] = True
            if original_value != True:
                conversions_made.append(f"{key}: '{original_value}' → True")
        elif value is False or value == "false" or value == "False":
            normalized[key] = False
            if original_value != False:
                conversions_made.append(f"{key}: '{original_value}' → False")
        elif value is None or value == "null" or value == "None":
            normalized[key] = None
            if value != None:
                conversions_made.append(f"{key}: '{original_value}' → None")
        elif isinstance(value, dict):
            normalized[key] = normalize_parameters(value)
        elif isinstance(value, list):
            normalized[key] = [normalize_parameters(item) if isinstance(item, dict) else item for item in value]
        else:
            normalized[key] = value
    
    # Log conversions for debugging
    if conversions_made:
        log.debug(f"normalize_parameters converted: {', '.join(conversions_made)}")
    
    return normalized


async def _mcp_jsonrpc(url: str, token: str, method: str, params: dict = None) -> dict:
    ssl_verify = toolkit.config.get("ckanext.chat.ssl_verify", True)
    async with aiohttp.ClientSession() as session:
        payload = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": method,
            "params": params or {},
        }
        headers = {"Authorization": token, "Content-Type": "application/json"}
        async with session.post(url, json=payload, headers=headers, ssl=ssl_verify) as resp:
            data = await resp.json()
            if "error" in data:
                raise RuntimeError(f"MCP error: {data['error'].get('message', data['error'])}")
            return data.get("result", {})


async def _mcp_fetch_data(url: str, token: str, action: str, params: dict) -> Optional[dict]:
    """Fetch data via MCP JSON-RPC, mapping CKAN action to MCP tool+operation."""
    action_to_mcp = {
        "package_search": ("ckan_package", "search"),
        "package_show": ("ckan_package", "show"),
        "package_list": ("ckan_package", "list"),
        "package_create": ("ckan_package", "create"),
        "package_update": ("ckan_package", "update"),
        "package_patch": ("ckan_package", "patch"),
        "resource_show": ("ckan_resource", "show"),
        "resource_search": ("ckan_resource", "search"),
        "resource_create": ("ckan_resource", "create"),
        "resource_update": ("ckan_resource", "update"),
        "resource_patch": ("ckan_resource", "patch"),
        "organization_list": ("ckan_organization", "list"),
        "organization_show": ("ckan_organization", "show"),
        "organization_create": ("ckan_organization", "create"),
        "organization_update": ("ckan_organization", "update"),
        "organization_patch": ("ckan_organization", "patch"),
        "group_list": ("ckan_group", "list"),
        "group_show": ("ckan_group", "show"),
        "group_create": ("ckan_group", "create"),
        "tag_list": ("ckan_tag", "list"),
        "user_show": ("ckan_user", "show"),
    }
    mapping = action_to_mcp.get(action)
    if not mapping:
        return None
    tool_name, operation = mapping
    try:
        call_args = {**params, "operation": operation}
        result = await _mcp_jsonrpc(url, token, "tools/call", {"name": tool_name, "arguments": call_args})
        content = result.get("content", [])
        texts = [c.get("text", "") for c in content if c.get("type") == "text"]
        if texts:
            try:
                return json.loads(texts[0])
            except (json.JSONDecodeError, IndexError):
                return {"raw": texts[0] if len(texts) == 1 else texts}
        return result
    except Exception as e:
        log.warning(f"MCP fetch failed for {action}, falling back to direct: {e}")
        return None


@agent.tool
@research_agent.tool
async def ckan_run(ctx: RunContext[Deps], command: str, parameters: dict={}) -> str:
    """
    Executes a CKAN action with the provided parameters.

    This function sends a command to the CKAN agent and waits for execution.
    It logs the command and parameters and handles possible timeouts
    and unexpected errors.
    Args:
        ctx (RunContext[Deps]): The context containing the dependencies for execution.
        command (str): The name of the CKAN action to be executed.
        parameters (dict): A dictionary of parameters required for the CKAN action.
    Returns:
        str: The result of the CKAN action as a JSON string, or an error message in case of failure.
    """
    if is_action_blocked(command):
        return json.dumps({"status": "fail", "action_name": command, "result": f"Action '{command}' is blocked. Destructive actions (_delete, _purge) are not allowed."})

    # Normalize parameters to handle JSON boolean/null conversions
    parameters = normalize_parameters(parameters)

    start_time = datetime.now(timezone.utc)
    log.info(f"ckan_run starting: action='{command}', params={json.dumps(parameters)[:100]}")
    
    try:
        r = await asyncio.wait_for(
            ckan_agent.run(
                f"Run the CKAN action: '{command}' with the parameters: {parameters}. "
                "If the action fails, suggest the correct action and explain it using 'get_ckan_action_details'.",
                deps=ctx.deps,
                usage_limits=UsageLimits(
                    request_limit=config.REQUEST_LIMIT_CKAN_RUN,
                    total_tokens_limit=config.MAX_TOKENS_CKAN_RUN
                ),
            ),
            timeout=config.CKAN_RUN_TIMEOUT
        )
        
        # Track usage metrics
        usage = r.usage()
        duration_ms = (datetime.now(timezone.utc) - start_time).total_seconds() * 1000
        log.info(f"ckan_run agent validation: action='{command}', "
                f"tokens=[request:{usage.request_tokens}, response:{usage.response_tokens}, total:{usage.total_tokens}], "
                f"duration_ms={duration_ms:.0f}")
        
        # Log what ckan_agent returned
        ckan_result = r.output
        log.info(f"ckan_run agent result: status={ckan_result.status}, "
                f"action={ckan_result.action_name}, "
                f"result_preview={str(ckan_result.result)[:100]}")
        
        if ckan_result.status == 'success':
            try:
                corrected_action = ckan_result.action_name or command
                corrected_params = ckan_result.parameters or parameters
                merged_params = merge_with_smart_defaults(corrected_action, corrected_params)

                response = None
                fetch_method = "direct"

                # Try MCP first if available
                if ctx.deps.mcp_url and ctx.deps.mcp_token:
                    response = await _mcp_fetch_data(
                        ctx.deps.mcp_url, ctx.deps.mcp_token,
                        corrected_action, merged_params,
                    )
                    if response is not None:
                        fetch_method = "mcp"

                # Fallback to direct toolkit call
                if response is None:
                    user = CKANmodel.User.get(user_reference=ctx.deps.user_id)
                    context = {
                        "user": user.name,
                        "auth_user_obj": user,
                        "model": CKANmodel,
                        "session": CKANmodel.Session,
                        "ignore_auth": False,
                    }
                    response = toolkit.get_action(corrected_action)(context, merged_params)

                truncated = smart_truncate_response(response)

                result_dict = ckan_result.model_dump()
                result_dict['result'] = truncated['data']
                result_dict['_truncated'] = truncated['truncated']
                result_dict['_truncation_method'] = truncated['truncation_method']
                result_dict['_total_items'] = truncated['total_items']
                result_dict['_showing_items'] = truncated['showing_items']
                result_dict['_estimated_tokens'] = truncated['estimated_tokens']

                total_duration_ms = (datetime.now(timezone.utc) - start_time).total_seconds() * 1000
                log.info(f"ckan_run data fetch complete: action='{command}', "
                        f"method={fetch_method}, "
                        f"truncation={truncated['truncation_method']}, "
                        f"items={truncated['showing_items']}/{truncated['total_items']}, "
                        f"total_duration_ms={total_duration_ms:.0f}")

                final_result = json.dumps(result_dict)
                log.debug(f"ckan_run final result size: {len(final_result)} chars")
                return final_result
            except Exception as e:
                log.error(f"ckan_run data fetch error: {str(e)[:200]}")
                return r.output.model_dump_json()
        
        # If failed, log and return as-is
        log.warning(f"ckan_run failed: status={ckan_result.status}, result={ckan_result.result[:200]}")
        return r.output.model_dump_json()
        
    except asyncio.TimeoutError:
        duration_ms = (datetime.now(timezone.utc) - start_time).total_seconds() * 1000
        log.error(f"ckan_run timeout: action='{command}', duration_ms={duration_ms:.0f}, limit=90000ms")
        return json.dumps({"status": "fail", "action_name": command, "result": "Timeout after 90 seconds", "comment": "Operation took too long"})
        
    except UsageLimitExceeded as e:
        log.error(f"ckan_run usage limit exceeded: action='{command}', limit={e}")
        return json.dumps({"status": "fail", "action_name": command, "result": f"Token limit exceeded: {e}", "comment": "Query too complex"})
        
    except ModelHTTPError as e:
        log.error(f"ckan_run API error: action='{command}', status={e.status_code if hasattr(e, 'status_code') else 'unknown'}")
        return json.dumps({"status": "fail", "action_name": command, "result": f"API error: {str(e)}", "comment": "Service unavailable"})
        
    except UnexpectedModelBehavior as e:
        log.error(f"ckan_run model behavior error: action='{command}', error={str(e)[:200]}")
        return json.dumps({"status": "fail", "action_name": command, "result": f"Model output validation failed: {str(e)}", "comment": "Invalid response format"})
        
    except Exception as e:
        duration_ms = (datetime.now(timezone.utc) - start_time).total_seconds() * 1000
        log.error(f"ckan_run unexpected error: action='{command}', error_type={type(e).__name__}, error={str(e)[:200]}, duration_ms={duration_ms:.0f}")
        return json.dumps({"status": "fail", "action_name": command, "result": f"Unexpected error: {type(e).__name__}: {str(e)}", "comment": "Internal error"})
    

#@ckan_agent.tool_plain
def ckan_url_patterns(endpoint: str = "") -> RouteModel:
    """Get URL Flask Blueprint routes to views in CKAN if the argument endpoint is None or empty it wil return a list of endpoints. If set to an endpoint it will return the RouteModel containing arguements and the pattern to create the url.

    Args:
        endpoint (str, optional): If empty returns a list of all possible endpoints. If set returns the details of the endpoint. Defaults to "".

    Returns:
        RouteModel: All details on the Route
    """
    routes=get_ckan_url_patterns(endpoint=endpoint)
    return routes

#@ckan_agent.tool_plain
def build_ckan_url(route: RouteModel, fill: Optional[Dict[str, Any]] = None) -> str:
    """
    Build a CKAN URL for the given endpoint and fill in URL variables.

    Args:
        endpoint (str): The CKAN endpoint to build a URL for.
        fill (Optional[Dict[str, Any]]): A dictionary mapping URL variable names to their values.
        base_url (Optional[str]): Override the CKAN base site URL.

    Returns:
        str: The fully constructed CKAN URL.

    Raises:
        ValueError: If the endpoint is not found or required variables are missing.
    """
    base_url= toolkit.config.get("ckan.site_url", "")
    return route.build_url(base_url=base_url or toolkit.config.get("ckan.site_url", ""), fill=fill)


@agent.tool_plain
@research_agent.tool_plain
@ckan_agent.tool_plain
def get_ckan_action_names() -> Dict[str,str]:
    """Lists all avalable CKAN actions by action name

    Returns:
        List[str]: List of names of CKAN actions
    """
    return get_ckan_actions()

# @agent.tool_plain
# @research_agent.tool_plain
@ckan_agent.tool_plain
def get_ckan_action_details(action: str) -> FuncSignature:
    """Returns the doc string of a CKAN action by action name

    Returns:
        FuncSignature: Doc string of the CKAN action
    """
    return get_ckan_action(action=action)


# @ckan_agent.tool_plain
# def get_action_info(action_key: str) -> dict:
#     """Get the doc string of an action

#     Args:
#         action_key (str): the str the acton is named after

#     Returns:
#         dict: a dictionary containing the doc string and the arguments definitions needed to run the action
#     """
#     from ckan.logic.action.get import help_show

#     func_model = FuncSignature(doc=help_show({}, {"name": action_key}))
#     return func_model.model_dump()




#@agent.tool
@rag_agent.tool
@ckan_agent.tool
def run_action(ctx: RunContext[Deps], action_name: str, parameters: Dict) -> Any:
    """Run CKAN actions with smart parameter filling and metrics.
    
    Returns ONLY metrics for ckan_agent validation (no data sent to LLM).
    Actual data fetching is done separately by ckan_run().

    Args:
        ctx (RunContext[Deps]): Instance of Agent dependencys at runtime
        action_name (str): Name of the action to run
        parameters (Dict): Dict of Parameters to be passed to the action

    Returns:
        Dict: Validation result with metrics only (no actual data)
    """
    if is_action_blocked(action_name):
        return {
            'success': False,
            'error': f"Action '{action_name}' is blocked. Destructive actions (_delete, _purge) are not allowed.",
            'error_type': 'ActionBlocked',
            'parameters_attempted': parameters
        }

    # Track what parameters were auto-added
    merged_parameters = merge_with_smart_defaults(action_name, parameters)
    params_added = {k: v for k, v in merged_parameters.items() if k not in parameters}
    
    user = CKANmodel.User.get(user_reference=ctx.deps.user_id)
    context = {
        "user": user.name,
        "auth_user_obj": user,
        "model": CKANmodel,
        "session": CKANmodel.Session,
        "ignore_auth": False,
    }
    
    try:
        # Execute CKAN action
        response = toolkit.get_action(action_name)(context, merged_parameters)
        
        # Measure response (but don't process it)
        json_str = json.dumps(response)
        response_size_bytes = len(json_str)
        estimated_tokens = response_size_bytes // 4
        
        # Count items in response
        items_count = 1
        if isinstance(response, list):
            items_count = len(response)
        elif isinstance(response, dict):
            if 'results' in response and isinstance(response['results'], list):
                items_count = len(response['results'])
            elif 'count' in response:
                items_count = response['count']
        
        # Return ONLY metrics (no data)
        return {
            'success': True,
            'action_name': action_name,
            'parameters_used': merged_parameters,
            'parameters_auto_added': params_added if params_added else None,
            'metrics': {
                'response_size_bytes': response_size_bytes,
                'estimated_tokens': estimated_tokens,
                'items_returned': items_count
            }
        }
        
    except Exception as e:
        # Return error with details
        return {
            'success': False,
            'error': str(e),
            'error_type': type(e).__name__,
            'parameters_attempted': merged_parameters
        }

def extract_resource_uuid(input_string: str) -> str:
    # UUID after 'resource/' in any CKAN resource url: .../download/<file>, .../markdown, .../highlight/<s>/<e>
    pattern = r'resource/([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[1-5][0-9a-fA-F]{3}-[89abAB][0-9a-fA-F]{3}-[0-9a-fA-F]{12})(?:/|$)'
    match = re.search(pattern, input_string)
    
    if match:
        return match.group(1)  # Gibt die gefundene UUID zurück
    else:
        return None

def extract_dataset_uuid(input_string: str) -> str:
    pattern = r'dataset/([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[1-5][0-9a-fA-F]{3}-[89abAB][0-9a-fA-F]{3}-[0-9a-fA-F]{12})/resource'
    match = re.search(pattern, input_string)
    
    if match:
        return match.group(1)  # Gibt die gefundene UUID zurück
    else:
        return None

# Internal helper (used by literature_analyse and read_passage); NOT a tool: handing agents whole
# documents is what literature_analyse is for.
async def get_resource_file_contents(
    resource_url: str,
    ssl_verify: bool = None,
) -> TextResource:
    """
    Retrieves the content of a resource stored in filetore, allows setting max_length of output and offset to extract a slice of content

    Args:
        resource_url (str): The download url of the CKAN resource
        ssl_verify (bool): Whether to verify SSL certificates. Defaults to config value.

    Returns:
        TextResource: The raw string content of the file retrieved
    """
    # Read SSL verification from config if not explicitly provided
    if ssl_verify is None:
        ssl_verify = toolkit.config.get("ckanext.chat.ssl_verify", True)
    
    ckan_url = toolkit.config.get("ckan.site_url")
    try:
        resource = TextResource(url=resource_url)
        resource_id = extract_resource_uuid(resource_url)
        if ckan_url in resource_url and resource_id:
            storage_path = toolkit.config.get("ckan.storage_path", "/var/lib/ckan/default")

            first_level_folder = resource_id[:3]
            second_level_folder = resource_id[3:6]
            file_name = resource_id[6:]

            file_path = os.path.join(
                storage_path,
                "resources",
                first_level_folder,
                second_level_folder,
                file_name,
            )

            log.debug(f"Loading CKAN resource file from: {file_path}")

            try:
                async with aiofiles.open(file_path, "r") as file:
                    resource.text = await file.read()
            except Exception as e:
                raise RuntimeError(f"Failed to read CKAN resource file: {e}")
        else:
            # Use pooled session from Deps - no need to create a new one!
            # This significantly improves performance for multiple downloads
            try:
                # Note: get_resource_file_contents is called from ctx where Deps has http_session
                # For now, create session here but this should be refactored to accept ctx
                async with aiohttp.ClientSession() as session:
                    async with session.get(resource_url, ssl=ssl_verify) as response:
                        response.raise_for_status()
                        content_type = response.headers.get("Content-Type", "")
                        if not content_type.startswith("text/"):
                            raise RuntimeError(f"Unsupported MIME type: {content_type}")
                        resource.text = await response.text()
            except Exception as e:
                resource.text = ""
                raise RuntimeError(f"Failed to download from {resource_url}: {e}")

        log.info(f"TextResource downloaded from {resource_url} with length: {resource.length}")
        return resource

    except Exception as e:
        # Recoverable for the agent (it may have guessed the id/url): tell it what to do instead
        # of failing the whole answer. Internal callers catch Exception and report it as a tool error.
        raise ModelRetry(
            f"Could not read the document at {resource_url}: {e}. Use the exact download url of an "
            "existing resource as returned by package_show (never construct resource ids or urls). "
            "If there is no suitable resource, say so."
        )

@agent.tool
@research_agent.tool
async def read_passage(ctx: RunContext[Deps], doc_url: str, start: int, end: int) -> TextSlice:
    """
    Read ONE short passage of a document by character range (at most a few thousand characters),
    for example a range from the string_slices of a literature_search result. Returns the text
    and a highlight url to cite. Use it ONLY when you already know where to read; if you do not
    know where the answer is, call literature_analyse instead.

    Args:
        doc_url: Exact url of the document as returned by a tool (never a made-up id or url)
        start: First character of the passage
        end: End of the passage (exclusive)
    """
    if start < 0 or end <= start:
        raise ModelRetry("start must be >= 0 and end must be greater than start")
    if document_access_denied(ctx.deps, doc_url):
        raise ModelRetry("The current user has no access to this document. Do not retry; tell the user.")
    doc = await get_resource_file_contents(resource_url=doc_url)  # raises ModelRetry if unreadable
    if start >= doc.length:
        raise ModelRetry(f"The document has only {doc.length} characters; start is beyond its end")
    return doc.extract_substring(offset=start, length=min(end - start, MAX_PRECISE_SLICE_CHARS))


@doc_agent.tool
async def get_text_slice(ctx: RunContext[TextResource], offset: int, length: int)->TextSlice:
    return ctx.deps.extract_substring(offset=offset, length=length)


MAX_PRECISE_SLICE_CHARS = 4000  # a cited passage should stay narrow


@doc_agent.tool
async def precise_text_slice(
    ctx: RunContext[TextResource],
    start_str: str,
    end_str: str,
    threshold: float = 0.9
) -> TextSlice:
    """
    Finds the start and end offsets of a text slice based on fuzzy matching of start and end strings.

    Args:
        ctx (RunContext[Deps]): The context containing the dependencies.
        start_str (str): The starting string to search for.
        end_str (str): The ending string to search for.
        threshold (float): The threshold for fuzzy matching (default is 0.9).

    Returns:
        Union[Tuple[int, int], str]: A tuple containing:
            - The start and end offsets if both strings are found.
            - An error message if the start string is not found.
    """
    if not ctx.deps.text:
        log.debug("No file loaded in Deps")
        return "No file loaded in Deps"

    text = ctx.deps.text

    def _as_slice(start: int, end: int) -> TextSlice:
        """Narrow passage as a TextSlice: its own highlight URL (start/end), capped length."""
        end = min(end, start + MAX_PRECISE_SLICE_CHARS, len(text))
        return ctx.deps.extract_substring(offset=start, length=end - start)

    # Try exact match first
    lower_text = text.lower()
    start_idx = lower_text.find(start_str.lower())
    if start_idx != -1:
        start_end_idx = start_idx + len(start_str)
        rel_end_idx = lower_text[start_end_idx:].find(end_str.lower())
        if rel_end_idx != -1:
            return _as_slice(start_idx, start_end_idx + rel_end_idx + len(end_str))

    # Fall back to fuzzy search
    start_match, start_idx, start_end_idx = await fuzzy_search_early_cancel(
        start_str, text, threshold
    )
    if start_idx < 0:
        return f"Start string not found: '{start_str}'"

    end_match, rel_end_idx, rel_end_idx_end = await fuzzy_search_early_cancel(
        end_str, text[start_end_idx:], threshold
    )
    if rel_end_idx < 0:
        # end not found: return a bounded passage from the start, not the rest of the document
        return _as_slice(start_idx, start_idx + MAX_PRECISE_SLICE_CHARS)

    return _as_slice(start_idx, start_end_idx + rel_end_idx_end)



def user_input_to_model_request(input_str: str) -> ModelRequest:
    user_prompt = UserPromptPart(content=input_str)
    return ModelRequest(parts=[user_prompt], kind="request")


def exception_to_model_response(exc: Exception) -> ModelResponse:
    if isinstance(
        exc,
        (
            UsageLimitExceeded,
            ModelRetry,
            UnexpectedModelBehavior,
            AgentRunError,
            ModelHTTPError,
            FallbackExceptionGroup,
        ),
    ):
        error_text = str(exc)
    else:
        error_text = f"An unexpected error occurred: {type(exc).__name__}: {exc}"
    error_part = TextPart(content=error_text)
    return ModelResponse(
        parts=[error_part],
        model_name="pydanticai",
        timestamp=datetime.now(timezone.utc),
        kind="response",
    )


async def get_embedding(chunks: List[str], model: str, api_url, vector_dim: int):
    if not isinstance(api_url, str):
        # must be OAI embeddings
        emb_r = await api_url.create(input=chunks, model=model, dimensions=vector_dim)
        return [vec.embedding for vec in emb_r.data]
    headers = {"accept": "application/json", "Content-Type": "application/json"}
    data = {"chunks": chunks, "model": model}
    response = requests.post(
        api_url, headers=headers, data=json.dumps(data), verify=False
    )

    if response.status_code == 200:
        return response.json()["embeddings"]
    else:
        return {"error": response.status_code, "message": response.text}


@rag_agent.tool
async def rag_search(
    ctx: RunContext[Deps], search_query: List[str], limit: int = 3
) -> List[RagHit]:
    """Vector rag serach using Milvus vector store

    Args:
        ctx (RunContext[Deps]): Instance of Agent dependencys at runtime, passed in by agent framework by default
        search_query (List[str]): A list of strings or which to do the vector search with.
        limit (int, optional): Limit for amount of Hits to be returned for the serach. Defaults to 3.

    Returns:
        List[RagHit]: List of RagHit instances as a result of rag search. the object provided a distance attribute with the metrics of similarity and an entity attribute containing the meta data of the vector entity in store.
    """
    if not ctx.deps.milvus_client or not ctx.deps.embeddings:
        return "The Milvus Client was not setup properly, no rag_search supported in the moment."
    else:
        query_vectors = await get_embedding(
            search_query,
            model=ctx.deps.embedding_model,
            api_url=ctx.deps.embeddings,
            vector_dim=ctx.deps.vector_dim,
        )
        if isinstance(query_vectors, dict):  # get_embedding returned an error
            log.warning(f"rag_search: embedding failed: {str(query_vectors)[:150]}")
            return "The query could not be embedded (embedding service error). Do not retry."
        num_results = 0
        hits = []
        found_sources = []  # raw source strings already found; later rounds skip them entirely
        # Goal: hits from up to `limit` DISTINCT sources. Each further round excludes the
        # sources already found (not just their chunks), so a store with fewer sources than
        # `limit` ends after the first round instead of digging through the same document.
        # Bounded as a safety net.
        for _round in range(MAX_RAG_SEARCH_ROUNDS):
            if num_results >= limit:
                break
            log.debug(f"{search_query} excluding {len(found_sources)} already found sources")
            try:
                search_res = ctx.deps.milvus_client.search(
                    collection_name=ctx.deps.collection_name,
                    data=query_vectors,
                    search_params={"metric_type": "COSINE", "params": {"level": 1}},
                    limit=6,
                    filter_params={"sources": found_sources} if found_sources else None,
                    filter="source not in {sources}" if found_sources else None,
                    output_fields=list(VectorMeta.__fields__.keys()),
                    consistency_level="Bounded",
                )
            except Exception as exc:
                log.warning(f"rag_search: Milvus search failed: {type(exc).__name__}: {str(exc)[:150]}")
                return "The vector search failed (Milvus unavailable or collection missing). Do not retry."
            new_hits = []
            round_sources = set()
            if search_res:
                for i in range(len(query_vectors)):
                    for item in search_res[i]:
                        entity = item.get("entity") or {}
                        raw_source = entity.get("source")
                        if raw_source:
                            round_sources.add(raw_source)
                        resource_id = entity.get("resource_id")
                        if not resource_id or not user_can_read_resource(ctx.deps, resource_id):
                            continue  # not visible to the requesting user
                        new_hits.append(RagHit(**item))
            fresh_sources = round_sources - set(found_sources)
            if not fresh_sources:
                # nothing (new) left in the store for this query
                break
            hits += new_hits
            # also exclude sources the user may not read, so later rounds can find readable ones
            found_sources += sorted(fresh_sources)
            num_results = len(set(h.entity.source for h in hits))
            log.debug(
                f"Rag search for:{search_query} with limit: {limit} returned {num_results} results."
            )
        returned_ids = {h.id for h in hits}
        if returned_ids and returned_ids <= ctx.deps.seen_chunk_ids:
            ctx.deps.dup_searches += 1
            log.info(
                f"rag_search: only already-seen chunks returned ({len(returned_ids)}), "
                f"duplicate search #{ctx.deps.dup_searches}"
            )
            return (
                "No new results: this query only matched chunks that were already returned "
                "in this conversation turn. The store has no additional matching sources. "
                "Do not search again; answer with the results you already have."
            )
        ctx.deps.dup_searches = 0
        ctx.deps.seen_chunk_ids |= returned_ids
        for h in hits:
            if h.entity.resource_id:
                ctx.deps.found_resource_ids.add(h.entity.resource_id)
            if h.entity.resource_id and h.entity.start is not None and h.entity.end is not None:
                ctx.deps.slices_by_resource.setdefault(h.entity.resource_id, set()).add(
                    (h.entity.start, h.entity.end)
                )
        return hits
        





def clean_search_results(deps: "Deps", results: list) -> list:
    """Keep only results the vector search really returned; merge duplicates; fill empty titles.

    The rag agent writes the result list itself, and with no hits it invents documents (e.g.
    https://example.com/...). Each result must point to a resource found by rag_search for this user.
    """
    kept: dict = {}
    for res in results or []:
        resource_id = extract_resource_uuid(str(res.source)) if res.source else None
        if not resource_id or resource_id not in deps.found_resource_ids:
            continue  # not returned by the search: invented
        if resource_id in kept:  # same document listed twice: merge its slices
            known = {(sl.start, sl.end) for sl in kept[resource_id].string_slices or []}
            for sl in res.string_slices or []:
                if (sl.start, sl.end) not in known:
                    kept[resource_id].string_slices = (kept[resource_id].string_slices or []) + [sl]
            continue
        if not (res.title or "").strip():
            res.title = unquote(str(res.source).rsplit("/", 1)[-1])  # file name beats "Untitled"
        kept[resource_id] = res
    return list(kept.values())


def markdown_view_url(source_url: str) -> Optional[str]:
    """Link to the rendered markdown view of the document behind a source/download URL.

    A document-level link (no highlight range), better for readers than the raw file URL.
    """
    res_uuid = extract_resource_uuid(source_url or "")
    pkg_uuid = extract_dataset_uuid(source_url or "")
    if not (res_uuid and pkg_uuid):
        return None
    route = get_ckan_url_patterns("markdown_view.markdown")
    if not isinstance(route, RouteModel):  # an error message string
        return None
    return route.build_url(
        base_url=toolkit.config.get("ckan.site_url"),
        fill={"pkg_id": pkg_uuid, "id": res_uuid},
    )


@agent.tool
@research_agent.tool
async def literature_search(
    ctx: RunContext[Deps], search_question: str, num_results: int = 5
) -> list[str]:
    start_time = datetime.now(timezone.utc)
    log.info(f"literature_search starting: query='{search_question[:100]}...', num_results={num_results}")
    if not ctx.deps.milvus_client:
        log.info("literature_search skipped: no vector store available")
        return json.dumps({
            "answer": "",
            "error": ["Document search (vector store) is not available right now, so no search "
                      "results can be given. Do not retry literature_search."],
        })
    if ctx.deps.dup_searches >= 2:
        log.info("literature_search skipped: previous searches found nothing new")
        return json.dumps({
            "answer": "",
            "error": ["No new results available: repeated searches only matched sources "
                      "that were already returned. Answer with the results you already have."],
        })
    
    for attempt in range(config.MAX_RETRIES_LITERATURE_SEARCH):
        try:
            log.debug(f"literature_search attempt {attempt+1}/{config.MAX_RETRIES_LITERATURE_SEARCH}")
            r = await asyncio.wait_for(
                rag_agent.run(
                    f"Search for documents using this question:{search_question}. You must return {num_results} results",
                    deps=ctx.deps,
                    usage_limits=UsageLimits(
                        request_limit=config.REQUEST_LIMIT_LITERATURE_SEARCH,
                        total_tokens_limit=config.MAX_TOKENS_LITERATURE_SEARCH
                    ),
                ),
                timeout=config.LITERATURE_SEARCH_TIMEOUT
            )
            
            # Track usage metrics
            usage = r.usage()
            duration_ms = (datetime.now(timezone.utc) - start_time).total_seconds() * 1000
            log.info(f"literature_search completed: attempt={attempt+1}, "
                    f"tokens=[request:{usage.request_tokens}, response:{usage.response_tokens}, total:{usage.total_tokens}], "
                    f"duration_ms={duration_ms:.0f}")
            
            r.output.results = clean_search_results(ctx.deps, r.output.results)
            if not r.output.results:
                r.output.answer = (
                    "No matching documents were found (or none that the current user may read). "
                    "Do not invent documents; say that nothing was found."
                )
            for lit_result in r.output.results:
                lit_result.view_url = markdown_view_url(str(lit_result.source)) if lit_result.source else None
            return r.output.model_dump_json()
            
        except asyncio.TimeoutError:
            duration_ms = (datetime.now(timezone.utc) - start_time).total_seconds() * 1000
            log.warning(f"literature_search timeout on attempt {attempt+1}/3, duration_ms={duration_ms:.0f}")
            if attempt == 2:  # Last attempt
                log.error(f"literature_search all retries timed out after {duration_ms:.0f}ms")
                raise RuntimeError("All literature_search retries timed out")
            continue
            
        except UsageLimitExceeded as e:
            log.error(f"literature_search usage limit exceeded on attempt {attempt+1}: {e}")
            return json.dumps({"answer": "", "error": [f"Token limit exceeded: {str(e)}"]})
            
        except ModelHTTPError as e:
            log.error(f"literature_search API error on attempt {attempt+1}: status={e.status_code if hasattr(e, 'status_code') else 'unknown'}")
            if attempt == 2:
                return json.dumps({"answer": "", "error": [f"API error: {str(e)}"]})
            continue
            
        except UnexpectedModelBehavior as e:
            log.error(f"literature_search model behavior error on attempt {attempt+1}: {str(e)[:200]}")
            if attempt == 2:
                return json.dumps({"answer": "", "error": [f"Model output validation failed: {str(e)}"]})
            continue
            
        except Exception as e:
            log.opt(exception=True).error(f"literature_search unexpected error on attempt {attempt+1}: error_type={type(e).__name__}, error={str(e)[:200]}")
            if attempt == 2:
                raise RuntimeError(f"All literature_search retries failed: {type(e).__name__}: {str(e)}")
            continue
    
    # Should not reach here, but just in case
    raise RuntimeError("All literature_search retries exhausted")

MAX_HINT_RANGES = 5
MAX_HINT_RANGE_CHARS = 12000  # larger ranges (e.g. very big chunks) say too little to be a useful hint


def _format_slice_hints(hint_slices, doc_length: int) -> str:
    """Build an optional prompt hint from vector-search slices; "" if none are usable."""
    ranges = []
    for sl in hint_slices or []:
        start, end = getattr(sl, "start", None), getattr(sl, "end", None)
        if start is None or end is None or not (0 <= start < end <= max(doc_length, end)):
            continue
        if end - start > MAX_HINT_RANGE_CHARS:
            continue
        ranges.append((start, end))
    ranges.sort()
    merged = []
    for start, end in ranges:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    merged = merged[:MAX_HINT_RANGES]
    if not merged:
        return ""
    listing = ", ".join(f"{a}-{b}" for a, b in merged)
    return (
        "**Hint (optional):** a vector search matched these character ranges of the document: "
        f"{listing}. Still scan the beginning for a table of contents first, then read these "
        "ranges with get_text_slice(offset, length) and verify them. They may be incomplete or "
        "off-topic; the answer can lie elsewhere.\n\n"
    )


async def _run_literature_analyse(
    doc: TextResource,
    question: str,
    ssl_verify: bool = None,
    hint_slices: Optional[list[StringSlice]] = None,
) -> list[str]:
    """
    Run the document analysis (see literature_analyse for the tool exposed to the agents).
    
    Args:
        doc: TextResource with document URL
        question: Question to answer
        ssl_verify: Whether to verify SSL certificates. Defaults to config value.
        hint_slices: OPTIONAL character ranges (start/end) of this document that a
            vector search found relevant (string_slices of a literature_search result
            for this same source). Only a hint; omit when there is no such result.
    
    Returns:
        JSON string with analysis results
    """
    # Read SSL verification from config if not explicitly provided
    if ssl_verify is None:
        ssl_verify = toolkit.config.get("ckanext.chat.ssl_verify", True)
    
    start_time = datetime.now(timezone.utc)
    log.info(f"literature_analyse starting: doc_url='{doc.url}', question='{question[:100]}...'")
    
    try:
        doc=await get_resource_file_contents(resource_url=str(doc.url),ssl_verify=ssl_verify)
        log.debug(f"literature_analyse loaded document: length={doc.length} chars")
    except Exception as e:
        log.error(f"literature_analyse failed to load document: error={str(e)[:200]}")
        return json.dumps({"answer": "", "source": str(doc.url), "error": [f"Failed to load document: {str(e)}"]})
    
    prompt = (
        f"Analyze the provided TextResource to determine whether it contains an answer to the question below.\n\n"
        f"**Question:** {question}\n\n"
    )
    hint_text = _format_slice_hints(hint_slices, doc.length)
    if hint_text:
        prompt += hint_text
    log.info(f"literature_analyse hints: {hint_text.strip()[:300] if hint_text else 'none'}")
    
    try:
        r = await asyncio.wait_for(
            doc_agent.run(
                prompt,
                deps=doc,
                usage_limits=UsageLimits(
                    request_limit=config.REQUEST_LIMIT_LITERATURE_ANALYSE,
                    total_tokens_limit=config.MAX_TOKENS_LITERATURE_ANALYSE
                ),
            ),
            timeout=config.LITERATURE_ANALYSE_TIMEOUT
        )
        
        # Track usage metrics
        usage = r.usage()
        duration_ms = (datetime.now(timezone.utc) - start_time).total_seconds() * 1000
        log.info(f"literature_analyse completed: "
                f"tokens=[request:{usage.request_tokens}, response:{usage.response_tokens}, total:{usage.total_tokens}], "
                f"duration_ms={duration_ms:.0f}")
        
        return r.output.model_dump_json()
        
    except asyncio.TimeoutError:
        duration_ms = (datetime.now(timezone.utc) - start_time).total_seconds() * 1000
        log.error(f"literature_analyse timeout after {duration_ms:.0f}ms, limit=120000ms")
        return json.dumps({"answer": "", "source": str(doc.url), "error": ["Analysis timeout after 120 seconds"]})
        
    except UsageLimitExceeded as e:
        log.error(f"literature_analyse usage limit exceeded: {e}")
        return json.dumps({"answer": "", "source": str(doc.url), "error": [f"Token limit exceeded: {str(e)}"]})
        
    except ModelHTTPError as e:
        log.error(f"literature_analyse API error: status={e.status_code if hasattr(e, 'status_code') else 'unknown'}")
        return json.dumps({"answer": "", "source": str(doc.url), "error": [f"API error: {str(e)}"]})
        
    except UnexpectedModelBehavior as e:
        log.error(f"literature_analyse model behavior error: {str(e)[:200]}")
        return json.dumps({"answer": "", "source": str(doc.url), "error": [f"Model output validation failed: {str(e)}"]})
        
    except Exception as e:
        duration_ms = (datetime.now(timezone.utc) - start_time).total_seconds() * 1000
        log.error(f"literature_analyse unexpected error: error_type={type(e).__name__}, error={str(e)[:200]}, duration_ms={duration_ms:.0f}")
        return json.dumps({"answer": "", "source": str(doc.url), "error": [f"Unexpected error: {type(e).__name__}: {str(e)}"]})


BLOCKED_ACTION_SUFFIXES = ("_delete", "_purge")



_RESOURCE_ID_RE = re.compile(r"/resource/([0-9a-fA-F-]{36})")


def _hints_for_doc(deps: "Deps", doc_url: str):
    """Chunk ranges found by earlier searches in this turn for the resource behind doc_url."""
    match = _RESOURCE_ID_RE.search(doc_url)
    ranges = deps.slices_by_resource.get(match.group(1)) if match else None
    return [StringSlice(start=a, end=b) for a, b in sorted(ranges)] if ranges else None


@agent.tool
@research_agent.tool
async def literature_analyse(
    ctx: RunContext[Deps],
    doc: TextResource,
    question: str,
    ssl_verify: bool = None,
    hint_slices: Optional[list[StringSlice]] = None,
) -> list[str]:
    """
    Analyze ONE document to answer a question. Call it ONCE per document: put every
    sub-question about that document into a single `question`. Repeated calls for the
    same document in one turn return the first result instead of analysing again.

    Args:
        doc: TextResource with document URL
        question: Question (or all sub-questions) to answer from this document
        ssl_verify: Whether to verify SSL certificates. Defaults to config value.
        hint_slices: Optional; filled in automatically from earlier searches if omitted.

    Returns:
        JSON string with analysis results
    """
    key = str(doc.url)
    if document_access_denied(ctx.deps, key):
        log.warning(f"literature_analyse: access denied for user {ctx.deps.user_id}: {key[-70:]}")
        return json.dumps({"answer": "", "source": key,
                           "error": ["You do not have access to this document. Do not retry."]})
    previous = ctx.deps.analyse_runs.get(key)
    if previous is not None:
        previous_question, task = previous
        log.info(f"literature_analyse: document already analysed this turn, reusing result: {key[-60:]}")
        raw = await asyncio.shield(task)
        try:
            data = json.loads(raw)
            data["note"] = (
                "This document was already analysed in this turn for the question: "
                f"{previous_question!r}. That result is returned; do not call literature_analyse "
                "again for this document."
            )
            return json.dumps(data)
        except (TypeError, ValueError):
            return raw

    if not hint_slices:
        hint_slices = _hints_for_doc(ctx.deps, key)
    task = asyncio.ensure_future(_run_literature_analyse(doc, question, ssl_verify, hint_slices))
    ctx.deps.analyse_runs[key] = (question, task)
    return await task


def is_action_blocked(action_name: str) -> bool:
    return any(action_name.endswith(suffix) for suffix in BLOCKED_ACTION_SUFFIXES)


def get_user_token(user_id: str) -> Optional[str]:
    user = CKANmodel.User.get(user_reference=user_id)
    if not user:
        log.error(f"get_user_token: user not found for id={user_id}")
        return None
    context = {
        "user": user.name,
        "auth_user_obj": user,
        "model": CKANmodel,
        "session": CKANmodel.Session,
        "ignore_auth": False,
    }
    try:
        existing_tokens = toolkit.get_action("api_token_list")(context, {"user": user.name})
        for tok in existing_tokens:
            if tok.get("name") == "chat_agent":
                toolkit.get_action("api_token_revoke")(context, {"jti": tok["id"]})
                break
    except Exception as e:
        log.warning(f"get_user_token: could not check/revoke existing tokens: {e}")

    try:
        response = toolkit.get_action("api_token_create")(context, {"user": user.name, "name": "chat_agent"})
    except Exception as e:
        log.error(f"get_user_token: token creation failed: {e}")
        return None
    if "token" in response:
        token = response["token"]
        if isinstance(token, bytes):
            token = token.decode("utf-8")
        return token
    return None
