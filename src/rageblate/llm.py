"""Thin LLM wrappers with an on-disk response cache: OpenAI (Responses API) and a local Ollama server.

Every request is keyed by (provider, model, system, user, max_output_tokens, temperature,
reasoning_effort) plus, for replicate draws, a `sample` index. Sample 0 is keyed exactly as
before the replicate feature existed, so earlier caches stay valid; samples >= 1 are extra,
independently-billed draws of the same prompt, used to measure the model's own run-to-run noise
(the "noise floor"). Re-running an ablation therefore costs nothing and returns byte-identical
answers - which is what makes runs reproducible and diffs between snapshots meaningful.

Two failure modes are made loud instead of silent:
  * a response that is not `completed` (typically: hidden reasoning tokens used up
    max_output_tokens) raises IncompleteResponseError and is NOT cached - a truncated answer
    would otherwise look like a corpus effect in the metrics;
  * a model that rejects `temperature` gets it dropped (once, remembered), because reasoning
    models do not accept sampling parameters. Fresh calls are then not deterministic; the
    cache is what keeps a finished run reproducible.

`OllamaLLM` has the same interface (key / is_cached / complete) for a model served by Ollama, e.g.
on a home PC reached over Tailscale. Its cache keys carry provider "ollama", so local and OpenAI
answers can never be mixed up, even under the same model name.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from .config import load_dotenv
from .paths import CACHE

PROVIDER = "openai"
CHARS_PER_TOKEN = 3.5  # conservative for English + arXiv ids: overestimates tokens, so the context check errs safe


class MissingAPIKeyError(RuntimeError):
    """OPENAI_API_KEY is not configured."""


class IncompleteResponseError(RuntimeError):
    """The API returned no usable answer (status != completed, or empty text)."""


class LocalServerError(RuntimeError):
    """The local model server is unreachable or rejected the request."""


class MissingLiteLLMConfigError(RuntimeError):
    """The LiteLLM gateway API key or base URL is not configured."""


def _write_cache(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record), encoding="utf-8")
    tmp.replace(path)  # atomic: no half-written cache files


@dataclass
class LLMResult:
    text: str
    cached: bool
    model: str
    usage: dict


class OpenAILLM:
    provider = PROVIDER
    paid = True

    def __init__(
        self,
        model: str,
        max_output_tokens: int = 3000,
        temperature: float | None = 0.0,
        reasoning_effort: str | None = None,
        cache_dir: Path = CACHE / "llm",
        client=None,
        base_url: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        provider: str = PROVIDER,
        api_mode: str = "responses",
        response_format: dict | None = None,
        base_url_env: str | None = None,
        sample_temperature: float | None = None,
    ):
        if api_mode not in {"responses", "chat_completions"}:
            raise ValueError(f"unsupported OpenAI API mode: {api_mode}")
        self.model, self.max_output_tokens, self.temperature = model, max_output_tokens, temperature
        # Replicates (sample >= 1) are drawn at sample_temperature when it is set, so they can differ (semantic
        # entropy, noise floor); sample 0 keeps `temperature`. None = replicates use `temperature` too (old behaviour).
        self.sample_temperature = sample_temperature
        self.reasoning_effort = reasoning_effort
        self.base_url, self.base_url_env, self.api_key_env, self.provider = (
            base_url,
            base_url_env,
            api_key_env,
            provider,
        )
        self.api_mode, self.response_format = api_mode, response_format
        self._client_scope = self.provider
        if self.provider == "litellm":
            load_dotenv()
            url = self.base_url or os.environ.get(self.base_url_env or "")
            if url and (urlsplit(url).scheme != "https" or not urlsplit(url).netloc):
                raise MissingLiteLLMConfigError("LITELLM_BASE_URL must be a valid HTTPS URL.")
            self._client_scope = f"{self.provider}:{url.rstrip('/')}" if url else self.provider
        self.cache_dir = Path(cache_dir)
        self._client = client
        self._send_temperature = True  # becomes False if the model rejects sampling parameters (reasoning models)
        self._send_temperature_checked = False

    def temperature_for(self, sample: int) -> float | None:
        """The temperature requested for this draw: `temperature` for sample 0, `sample_temperature` (if set) after."""
        return self.sample_temperature if (sample and self.sample_temperature is not None) else self.temperature

    def _get_client(self):
        if self._client is None:
            load_dotenv()
            base_url = self.base_url or (os.environ.get(self.base_url_env) if self.base_url_env else None)
            if self.provider == "litellm" and not base_url:
                raise MissingLiteLLMConfigError(
                    f"{self.base_url_env or 'LiteLLM base URL'} is not set. Configure the LiteLLM base URL in .env."
                )
            if not os.environ.get(self.api_key_env):
                if self.api_key_env == "OPENAI_API_KEY":
                    raise MissingAPIKeyError(
                        "OPENAI_API_KEY is not set. Put OPENAI_API_KEY=... in .env (git-ignored) "
                        "or export it. For an offline run use --answerer extractive."
                    )
                raise MissingLiteLLMConfigError(
                    f"{self.api_key_env} is not set. Put it in the git-ignored .env file on this device."
                )
            from openai import OpenAI

            client_kwargs = {"max_retries": 5, "api_key": os.environ[self.api_key_env]}
            if base_url:
                parsed = urlsplit(base_url)
                if self.provider == "litellm" and not parsed.path.rstrip("/").endswith("/v1"):
                    base_url = f"{base_url.rstrip('/')}/v1"
                client_kwargs["base_url"] = base_url
            self._client = OpenAI(**client_kwargs)
        return self._client

    def key(self, system: str, user: str, sample: int = 0) -> str:
        fields = {
            "provider": self._client_scope,
            "model": self.model,
            "system": system,
            "user": user,
            "max_output_tokens": self.max_output_tokens,
            # unchanged for sample 0, and for every draw when sample_temperature is None, so old cache keys stay valid
            "temperature": self.temperature_for(sample),
            "reasoning_effort": self.reasoning_effort,
        }
        if self.api_mode != "responses" or self.response_format is not None:
            fields.update(api_mode=self.api_mode, response_format=self.response_format)
        if sample:  # only replicates get the field, so sample 0 keeps its pre-replicate key
            fields["sample"] = int(sample)
        return hashlib.sha256(json.dumps(fields, sort_keys=True).encode("utf-8")).hexdigest()

    _key = key  # backwards-compatible name

    def describe_model(self) -> str:
        return f"{self.provider}:{self.model}:{self.reasoning_effort or 'default'}"

    def is_cached(self, system: str, user: str, sample: int = 0) -> bool:
        return (self.cache_dir / f"{self.key(system, user, sample)}.json").exists()

    def complete(self, system: str, user: str, sample: int = 0) -> LLMResult:
        path = self.cache_dir / f"{self.key(system, user, sample)}.json"
        if path.exists():
            rec = json.loads(path.read_text(encoding="utf-8"))
            return LLMResult(rec["text"], True, rec["model"], rec.get("usage", {}))

        client = self._get_client()
        if self.api_mode == "responses":
            kwargs = {
                "model": self.model,
                "instructions": system,
                "input": user,
                "max_output_tokens": self.max_output_tokens,
                "store": False,  # do not keep the request on OpenAI's side
            }
            if self.reasoning_effort and self.reasoning_effort != "none":
                kwargs["reasoning"] = {"effort": self.reasoning_effort}
            create = client.responses.create
        else:
            kwargs = {
                "model": self.model,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "max_tokens": self.max_output_tokens,
            }
            if self.reasoning_effort and self.reasoning_effort != "none":
                kwargs["reasoning_effort"] = self.reasoning_effort
            if self.model.lower().startswith("qwen"):
                kwargs["extra_body"] = {"enable_thinking": self.reasoning_effort != "none"}
                if self.reasoning_effort == "none":
                    kwargs["extra_body"]["thinking_budget"] = 0
            if self.response_format:
                kwargs["response_format"] = self.response_format
            create = client.chat.completions.create
        temperature = self.temperature_for(sample)
        sent = temperature is not None and self._send_temperature
        t0 = time.perf_counter()
        if sent and not self._send_temperature_checked:
            try:
                resp = create(**kwargs, temperature=temperature)
                self._send_temperature_checked = True
            except Exception as e:  # reasoning models may reject sampling parameters
                if type(e).__name__ == "BadRequestError" and "temperature" in str(e).lower():
                    self._send_temperature = False
                    self._send_temperature_checked = True
                    sent = False  # draws then vary by the model's own sampling, not by our temperature
                    resp = create(**kwargs)
                else:
                    raise
        else:
            resp = create(**kwargs, **({"temperature": temperature} if sent else {}))
        elapsed_ns = int((time.perf_counter() - t0) * 1e9)

        if self.api_mode == "responses":
            usage = {"input_tokens": resp.usage.input_tokens, "output_tokens": resp.usage.output_tokens}
            reasoning_tokens = getattr(getattr(resp.usage, "output_tokens_details", None), "reasoning_tokens", None)
            text = resp.output_text or ""
            status = getattr(resp, "status", "completed")
            reason = getattr(getattr(resp, "incomplete_details", None), "reason", None)
        else:
            choice = resp.choices[0]
            message = choice.message
            text = message.content or ""
            status = "completed" if choice.finish_reason == "stop" else choice.finish_reason
            reason = None
            details = getattr(resp.usage, "completion_tokens_details", None)
            usage = {"input_tokens": resp.usage.prompt_tokens, "output_tokens": resp.usage.completion_tokens}
            reasoning_tokens = getattr(details, "reasoning_tokens", None)
        if reasoning_tokens is not None:
            usage["reasoning_tokens"] = reasoning_tokens
        # wall-clock seconds of the request, in ns under Ollama's key so the time report (section 15) reads both alike
        usage["total_duration"] = elapsed_ns

        if status != "completed" or not text.strip():
            raise IncompleteResponseError(
                f"{self.model} returned no usable answer (status={status}, reason={reason}, usage={usage}). "
                "Raise max_output_tokens or lower reasoning_effort in configs/rag.yaml, then re-run: "
                "calls that already completed are cached and cost nothing."
            )

        _write_cache(
            path,
            {
                "text": text,
                "model": self.model,
                "provider": self.provider,
                "response_model": getattr(resp, "model", None),  # the dated snapshot the alias resolved to
                "usage": usage,
                "status": status,
                "temperature_sent": sent,
                "temperature": temperature if sent else None,
                "reasoning_effort": self.reasoning_effort,
                "sample": int(sample),
            },
        )
        return LLMResult(text, False, self.model, usage)


def _normalise_host(host: str) -> str:
    """`homepc`, `homepc:11434` or `http://homepc:11434/` -> `http://homepc:11434`."""
    host = host.strip().rstrip("/")
    if "://" not in host:
        host = f"http://{host}"
    if host.count(":") == 1:  # only the scheme's colon: no port given
        host += ":11434"
    return host


RETRY_WAITS = (10, 30, 60)  # seconds before each retry of an unreachable server (~100 s in all)


def _http_post_json(url: str, payload: dict | None, timeout: float, retries: int = len(RETRY_WAITS)) -> dict:
    """POST (or GET when payload is None) JSON with the standard library; raises LocalServerError.

    Only *connection* failures are retried (the PC sleeping, Tailscale reconnecting): the request never
    reached the model, so a retry cannot change the answer. An HTTP error from the server is not retried."""
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:300]
            raise LocalServerError(f"Ollama returned HTTP {e.code} for {url}: {detail}") from None
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if attempt < retries:
                wait = RETRY_WAITS[min(attempt, len(RETRY_WAITS) - 1)]
                print(f"  Ollama unreachable ({e}); retry {attempt + 1}/{retries} in {wait}s", flush=True)
                time.sleep(wait)
                continue
            raise LocalServerError(
                f"cannot reach Ollama at {url} ({e}). Is Tailscale up on both machines, and is Ollama listening on "
                "the Tailscale interface (OLLAMA_HOST=0.0.0.0 on the PC)?"
            ) from None


class LiteLLMChatLLM(OpenAILLM):
    """OpenAI-compatible LiteLLM gateway using cached chat-completion requests."""

    paid = True

    def __init__(
        self,
        model: str,
        max_output_tokens: int = 4096,
        temperature: float | None = 0.0,
        reasoning_effort: str | None = None,
        cache_dir: Path = CACHE / "llm",
        client=None,
        response_format: dict | None = None,
        sample_temperature: float | None = None,
    ):
        super().__init__(
            model=model,
            max_output_tokens=max_output_tokens,
            temperature=temperature,
            reasoning_effort=reasoning_effort,
            cache_dir=cache_dir,
            client=client,
            base_url_env="LITELLM_BASE_URL",
            api_key_env="LITELLM_API_KEY",
            provider="litellm",
            api_mode="chat_completions",
            response_format=response_format,
            sample_temperature=sample_temperature,
        )


class OllamaLLM:
    """A model served by Ollama's native /api/chat (not its OpenAI-compatible endpoint: only the native
    API lets us set `num_ctx` per request).

    Why num_ctx matters: Ollama's default context window is small and an over-long prompt is
    truncated *silently*. Our prompts (question + k abstracts) are ~2.5k tokens, so a truncated
    prompt would drop abstracts and look like a corpus effect. Two guards make that loud:
    a pre-flight size check, and a post-hoc check that the server did not fill the whole window.

    Replicate draws (`sample` >= 1) use seed = seed + sample. With temperature 0 decoding is greedy,
    so replicates are identical by construction: the noise floor is then 0, not measured. Set
    `sample_temperature` (e.g. 0.7) to draw replicates at that temperature while sample 0 stays greedy: the
    point estimate is deterministic and the replicates measure sampling spread (noise floor, semantic entropy).
    Replicate keys then carry the temperature actually used, so they never collide with greedy replicates.

    `format` (a JSON schema, or "json") constrains the output (used by the judge); it joins the cache key only
    when set, so answer keys are unchanged.
    """

    provider = "ollama"
    paid = False

    def __init__(
        self,
        model: str,
        host: str | None = None,
        num_ctx: int = 8192,
        max_output_tokens: int = 1024,
        temperature: float = 0.0,
        think: bool | None = False,
        seed: int = 0,
        timeout: float = 600.0,
        retries: int = len(RETRY_WAITS),
        cache_dir: Path = CACHE / "llm",
        post=None,
        sample_temperature: float | None = None,
        format: dict | str | None = None,
        keep_alive: str | int = "30m",
    ):
        load_dotenv()
        self.sample_temperature, self.format, self.keep_alive = sample_temperature, format, keep_alive
        self.model, self.num_ctx, self.max_output_tokens = model, num_ctx, max_output_tokens
        self.temperature, self.think, self.seed, self.timeout = temperature, think, seed, timeout
        # .env wins over the config, so the PC's Tailscale name need not be committed
        self.host = _normalise_host(os.environ.get("RAGEBLATE_OLLAMA_HOST") or host or "localhost")
        # plan.usage_stats and the answerer name read this; for Ollama it records thinking on/off
        self.reasoning_effort = {True: "think", False: "no-think", None: None}[think]
        self.cache_dir = Path(cache_dir)
        self._post = post or (lambda url, payload: _http_post_json(url, payload, self.timeout, retries))
        self._digest: str | None = None

    def temperature_for(self, sample: int) -> float:
        """Greedy (self.temperature) for the primary draw; sample_temperature, if set, for replicates."""
        return self.sample_temperature if (sample and self.sample_temperature is not None) else self.temperature

    def key(self, system: str, user: str, sample: int = 0) -> str:
        fields = {
            "provider": self.provider,
            "model": self.model,
            "system": system,
            "user": user,
            "max_output_tokens": self.max_output_tokens,
            "temperature": self.temperature_for(sample),
            "think": self.think,
            "num_ctx": self.num_ctx,
            "seed": self.seed,
        }
        if sample:
            fields["sample"] = int(sample)
        if self.format is not None:
            fields["format"] = self.format
        return hashlib.sha256(json.dumps(fields, sort_keys=True).encode("utf-8")).hexdigest()

    def is_cached(self, system: str, user: str, sample: int = 0) -> bool:
        return (self.cache_dir / f"{self.key(system, user, sample)}.json").exists()

    def model_digest(self) -> str | None:
        """The exact weights behind the tag (provenance: a re-pulled tag can point at new weights)."""
        if self._digest is None:
            try:
                tags = self._post(f"{self.host}/api/tags", None)
                self._digest = next(
                    (m.get("digest") for m in tags.get("models", []) if m.get("name") == self.model), ""
                )
            except LocalServerError:
                self._digest = ""
        return self._digest or None

    def complete(self, system: str, user: str, sample: int = 0) -> LLMResult:
        path = self.cache_dir / f"{self.key(system, user, sample)}.json"
        if path.exists():
            rec = json.loads(path.read_text(encoding="utf-8"))
            return LLMResult(rec["text"], True, rec["model"], rec.get("usage", {}))

        est_prompt = (len(system) + len(user)) / CHARS_PER_TOKEN
        if est_prompt + self.max_output_tokens > self.num_ctx:
            raise IncompleteResponseError(
                f"prompt (~{est_prompt:,.0f} tokens) + max_output_tokens ({self.max_output_tokens}) does not fit "
                f"num_ctx={self.num_ctx}; Ollama would silently truncate it. Raise ollama.num_ctx in configs/rag.yaml."
            )
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "stream": False,
            "options": {
                "num_ctx": self.num_ctx,
                "num_predict": self.max_output_tokens,
                "temperature": self.temperature_for(sample),
                "seed": self.seed + int(sample),
            },
            "keep_alive": self.keep_alive,  # keep the model in memory between calls ("30m"); 0 = unload after
        }
        if self.format is not None:
            payload["format"] = self.format
        if self.think is not None:  # omitted for models that have no thinking mode
            payload["think"] = self.think
        resp = self._post(f"{self.host}/api/chat", payload)

        usage = {"input_tokens": resp.get("prompt_eval_count", 0), "output_tokens": resp.get("eval_count", 0)}
        for k in (
            "total_duration",
            "load_duration",
            "prompt_eval_duration",
            "eval_duration",
        ):  # ns; for the time report
            if k in resp:
                usage[k] = resp[k]
        text = ((resp.get("message") or {}).get("content") or "").strip()
        reason = resp.get("done_reason")
        if reason == "length" or not text:
            raise IncompleteResponseError(
                f"{self.model} returned no usable answer (done_reason={reason}, usage={usage}). "
                "Raise ollama.max_output_tokens (and num_ctx) in configs/rag.yaml, or set think: false."
            )
        if usage["input_tokens"] >= self.num_ctx - 16:
            raise IncompleteResponseError(
                f"the prompt filled the whole context window ({usage['input_tokens']} >= num_ctx={self.num_ctx}): "
                "Ollama has probably truncated it. Raise ollama.num_ctx in configs/rag.yaml."
            )

        _write_cache(
            path,
            {
                "text": text,
                "model": self.model,
                "provider": self.provider,
                "host": self.host,
                "model_digest": self.model_digest(),
                "usage": usage,
                "status": reason,
                "num_ctx": self.num_ctx,
                "think": self.think,
                "reasoning_effort": self.reasoning_effort,
                "sample": int(sample),
                "temperature": self.temperature_for(sample),
            },
        )
        return LLMResult(text, False, self.model, usage)

    def unload(self) -> None:
        """Ask Ollama to drop the model from memory now (one model at a time on a 24 GB Mac)."""
        try:
            self._post(f"{self.host}/api/generate", {"model": self.model, "keep_alive": 0})
        except LocalServerError:
            pass
