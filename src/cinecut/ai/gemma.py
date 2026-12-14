"""Offline local Gemma backend via Ollama or OpenAI-compatible server."""

from __future__ import annotations

import base64
from typing import Any
from urllib.parse import urlparse

import httpx
from pydantic import ValidationError

from cinecut.ai.base import AIBackendError
from cinecut.ai.prompts import (
    build_contact_sheets,
    build_editing_prompt,
    build_script_prompt,
    build_song_recommendation_prompt,
    build_video_brief_prompt,
)
from cinecut.schemas import (
    AudioAnalysis,
    EditScript,
    EditTimelineDraft,
    ShotCatalog,
    SongRecommendationList,
    VideoBrief,
)

_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


def validate_gemma_url(url: str, *, allow_remote: bool = False) -> str:
    """Enforce loopback URLs by default or opt-in HTTPS remote tunnels."""
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if host in _LOCAL_HOSTS:
        if parsed.scheme not in ("http", "https"):
            raise AIBackendError(
                f"Refusing invalid URL scheme under --engine gemma: {url!r}. "
                "Use http:// or https:// on localhost."
            )
        return url.rstrip("/")
    if not allow_remote:
        raise AIBackendError(
            f"Refusing non-local URL under --engine gemma: {url!r}. "
            "Use localhost, 127.0.0.1, ::1, or pass --allow-remote-gemma "
            "for HTTPS tunnels."
        )
    if parsed.scheme != "https" or not host:
        raise AIBackendError(f"Remote Gemma URL must use https://: {url!r}.")
    return url.rstrip("/")


_validate_local_url = validate_gemma_url


class GemmaBackend:
    """100% offline local or opt-in HTTPS tunnel Gemma backend."""

    def __init__(
        self,
        local_url: str = "http://127.0.0.1:11434",
        model: str = "gemma4:e4b",
        client: httpx.Client | None = None,
        max_retries: int = 2,
        allow_remote: bool = False,
        timeout: float = 240.0,
        num_ctx: int = 16384,
    ) -> None:
        """Initialize GemmaBackend with URL guard and T4-safe context cap."""
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0.")
        if num_ctx < 1024:
            raise ValueError("num_ctx must be >= 1024.")
        self.base_url = validate_gemma_url(local_url, allow_remote=allow_remote)
        self.model = model
        self.max_retries = max_retries
        self.allow_remote = allow_remote
        self.num_ctx = num_ctx
        self._client = client or httpx.Client(
            timeout=timeout, trust_env=False, follow_redirects=False
        )

    def _chat_structured(
        self,
        prompt: str,
        catalog: ShotCatalog | None,
        schema_cls: Any,
        schema_name: str,
        *,
        extra_images: list[bytes] | None = None,
        max_shots: int = 48,
    ) -> Any:
        """Query Ollama `/api/chat` with keyframes and bounded JSON repair."""
        raw_images = (
            list(extra_images)
            if extra_images is not None
            else (
                build_contact_sheets(catalog.shots, max_shots=max_shots)
                if catalog is not None
                else []
            )
        )
        images_b64 = [
            base64.b64encode(img).decode("ascii") for img in raw_images
        ]

        full_prompt = prompt
        if images_b64:
            full_prompt += (
                "\nAttached images are labeled contact sheets "
                "(tiles stamped with shot_id or [MM:SS])."
            )

        messages: list[dict[str, object]] = [
            {
                "role": "user",
                "content": full_prompt,
                **({"images": images_b64} if images_b64 else {}),
            }
        ]
        schema = schema_cls.model_json_schema()

        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            payload = {
                "model": self.model,
                "messages": messages,
                "stream": False,
                "format": schema,
                "options": {"num_ctx": self.num_ctx},
            }
            try:
                resp = self._client.post(
                    f"{self.base_url}/api/chat", json=payload
                )
                resp.raise_for_status()
                body = resp.json()
                message = body.get("message")
                if not isinstance(message, dict):
                    raise AIBackendError(
                        "Unexpected Ollama response shape (missing message)."
                    )
                content = str(message.get("content", ""))
            except (httpx.HTTPError, ValueError, AttributeError) as exc:
                raise AIBackendError(
                    f"Local Gemma server error at {self.base_url}: {exc}"
                ) from exc

            try:
                return schema_cls.model_validate_json(content)
            except ValidationError as exc:
                last_err = exc
                if attempt < self.max_retries:
                    messages.append(
                        {"role": "assistant", "content": content[:500]}
                    )
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "Your JSON failed schema validation: "
                                f"{str(exc)[:300]}. Return ONLY valid JSON "
                                f"matching {schema_name}."
                            ),
                        }
                    )

        raise AIBackendError(
            f"Gemma failed to produce valid JSON after retries: {last_err}"
        )

    def summarize_video(
        self,
        overview_sheet: bytes,
        *,
        duration_ms: int,
        vibe: str,
        source_title: str = "",
        subject: str | None = None,
    ) -> VideoBrief:
        """Scout an uncropped overview grid via local Ollama `/api/chat`."""
        prompt = build_video_brief_prompt(
            duration_ms, vibe, source_title=source_title, subject=subject
        )
        result: VideoBrief = self._chat_structured(
            prompt,
            None,
            VideoBrief,
            "VideoBrief",
            extra_images=[overview_sheet],
        )
        return result

    def generate_script(
        self,
        audio: AudioAnalysis,
        catalog: ShotCatalog,
        vibe: str,
        *,
        brief: VideoBrief | None = None,
        subject: str | None = None,
    ) -> EditScript:
        """Write an `EditScript` storyboard via local Ollama `/api/chat`."""
        result: EditScript = self._chat_structured(
            build_script_prompt(
                audio,
                catalog,
                vibe,
                candidate_limit=48,
                brief=brief,
                subject=subject,
            ),
            catalog,
            EditScript,
            "EditScript",
            max_shots=48,
        )
        return result

    def generate_draft(
        self,
        audio: AudioAnalysis,
        catalog: ShotCatalog,
        vibe: str,
        *,
        script: EditScript | None = None,
        brief: VideoBrief | None = None,
        subject: str | None = None,
    ) -> EditTimelineDraft:
        """Query local Ollama `/api/chat` with bounded JSON repair retries."""
        result: EditTimelineDraft = self._chat_structured(
            build_editing_prompt(
                audio,
                catalog,
                vibe,
                script=script,
                candidate_limit=48,
                brief=brief,
                subject=subject,
            ),
            catalog,
            EditTimelineDraft,
            "EditTimelineDraft",
            max_shots=48,
        )
        if script is not None and result.script is None:
            result = result.model_copy(update={"script": script})
        return result

    def recommend_songs(
        self,
        catalog: ShotCatalog,
        vibe: str,
        count: int = 5,
    ) -> SongRecommendationList:
        """Recommend fitting songs via local Ollama `/api/chat`."""
        result: SongRecommendationList = self._chat_structured(
            build_song_recommendation_prompt(catalog, vibe, count=count),
            catalog,
            SongRecommendationList,
            "SongRecommendationList",
        )
        return result
