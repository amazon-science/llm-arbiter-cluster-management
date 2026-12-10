"""
LLM client for the arbiter and for (optional) cluster-label generation.

Two interchangeable backends with the same `invoke` / `invoke_json` / `stats` surface:

* ``bedrock``   (default, the configuration used for the paper): Amazon Bedrock Converse API,
  credentials from the standard boto3 chain (env vars, ~/.aws profile via AWS_PROFILE, SSO,
  instance role). For Opus 4.x models no ``inferenceConfig`` is sent, because those models reject
  ``temperature``; this is exactly how the paper's arbiter was called.
* ``anthropic``: the Anthropic Messages API via the official ``anthropic`` SDK
  (``ANTHROPIC_API_KEY`` or an ``ant auth login`` profile). Provided for convenience; the paper's
  numbers were produced on Bedrock, and cross-endpoint parity has not been measured.

Token usage is recorded when the backend returns it. (The paper reports cost in arbiter calls
because token usage was not captured at the time.)
"""
from __future__ import annotations

import json
import logging
import time

from . import config as cf

logger = logging.getLogger(__name__)


def _extract_json(text: str):
    """Parse a JSON array/object, tolerating a ```json fenced block around it."""
    text = text.strip()
    if "```" in text:
        for part in text.split("```")[1:]:
            cand = part.strip()
            if cand.startswith("json"):
                cand = cand[4:].strip()
            if cand.startswith("[") or cand.startswith("{"):
                text = cand
                break
    return json.loads(text)


class LLMClient:
    def __init__(self, backend: str = cf.ARBITER_BACKEND, model_id: str | None = None,
                 temperature: float | None = None, max_tokens: int | None = None,
                 region: str = cf.BEDROCK_REGION):
        if backend not in ("bedrock", "anthropic"):
            raise ValueError(f"Unknown backend {backend!r}")
        self.backend = backend
        self.model_id = model_id or (cf.ARBITER_MODEL_BEDROCK if backend == "bedrock"
                                     else cf.ARBITER_MODEL_ANTHROPIC)
        # Opus 4.x rejects sampling parameters; never send them for those models.
        self.temperature = None if "opus-4" in self.model_id else temperature
        self.max_tokens = max_tokens
        self.call_count = 0
        self.input_tokens = 0
        self.output_tokens = 0

        if backend == "bedrock":
            import boto3
            from botocore.config import Config
            self._client = boto3.client("bedrock-runtime", region_name=region,
                                        config=Config(read_timeout=cf.LLM_READ_TIMEOUT_SEC))
        else:
            import anthropic
            self._client = anthropic.Anthropic(timeout=cf.LLM_READ_TIMEOUT_SEC)
        logger.info(f"LLMClient backend={backend} model={self.model_id}")

    # ── raw call ────────────────────────────────────────────────────────────────────────────
    def invoke(self, prompt: str) -> str:
        self.call_count += 1
        if self.backend == "bedrock":
            inference = {}
            if self.temperature is not None:
                inference["temperature"] = self.temperature
            if self.max_tokens is not None:
                inference["maxTokens"] = self.max_tokens
            resp = self._client.converse(
                modelId=self.model_id,
                messages=[{"role": "user", "content": [{"text": prompt}]}],
                inferenceConfig=inference,
            )
            usage = resp.get("usage", {})
            self.input_tokens += usage.get("inputTokens", 0)
            self.output_tokens += usage.get("outputTokens", 0)
            return resp["output"]["message"]["content"][0]["text"]

        kwargs = {"model": self.model_id, "max_tokens": self.max_tokens or 16000,
                  "messages": [{"role": "user", "content": prompt}]}
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        resp = self._client.messages.create(**kwargs)
        self.input_tokens += resp.usage.input_tokens
        self.output_tokens += resp.usage.output_tokens
        return "".join(b.text for b in resp.content if b.type == "text")

    # ── JSON call (arbiter) ─────────────────────────────────────────────────────────────────
    def invoke_json(self, prompt: str, retries: int = cf.JSON_PARSE_RETRIES):
        """Invoke and parse JSON. Re-asks on a parse failure; returns None after `retries`."""
        for attempt in range(retries + 1):
            text = self.invoke(prompt)
            try:
                return _extract_json(text)
            except json.JSONDecodeError:
                if attempt < retries:
                    logger.warning(f"JSON parse failed (attempt {attempt + 1}), retrying...")
                    time.sleep(1)
                else:
                    logger.error(f"JSON parse failed after {retries + 1} attempts: {text[:120]}")
                    return None

    @property
    def stats(self) -> dict:
        return {"calls": self.call_count, "model": self.model_id,
                "input_tokens": self.input_tokens, "output_tokens": self.output_tokens}


def arbiter_client(backend: str = cf.ARBITER_BACKEND, model_id: str | None = None) -> LLMClient:
    """The arbiter as configured in the paper (Opus 4.8, no sampling parameters)."""
    return LLMClient(backend=backend, model_id=model_id)


def label_client(backend: str = cf.ARBITER_BACKEND) -> LLMClient:
    """Client for regenerating initial cluster labels (Sonnet 4, temperature 0.1)."""
    model = cf.LABEL_MODEL_BEDROCK if backend == "bedrock" else cf.LABEL_MODEL_ANTHROPIC
    return LLMClient(backend=backend, model_id=model, temperature=cf.LABEL_TEMPERATURE,
                     max_tokens=cf.LABEL_MAX_TOKENS)
