from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Iterable

from config import AppConfig
from models import ChunkRecord


logger = logging.getLogger(__name__)


@dataclass
class AnswerGenerator:
    config: AppConfig

    def generate(self, question: str, chunks: list[tuple[ChunkRecord, float]], conversation_context: str = "") -> str:
        provider = self.config.llm_provider.lower()
        if provider == "openai":
            return self._generate_openai(question, chunks, conversation_context)
        if provider == "ollama":
            return self._generate_ollama(question, chunks, conversation_context)
        return self._generate_extractive(question, chunks, conversation_context)

    def stream_generate(
        self, question: str, chunks: list[tuple[ChunkRecord, float]], conversation_context: str = ""
    ) -> Iterable[str]:
        provider = self.config.llm_provider.lower()
        if provider == "openai":
            yield from self._stream_openai(question, chunks, conversation_context)
            return
        if provider == "ollama":
            yield from self._stream_ollama(question, chunks, conversation_context)
            return
        yield from self._stream_extractive(question, chunks, conversation_context)

    def generate_from_prompt(self, prompt: str, fallback_text: str) -> tuple[str, str]:
        """Generate text from a custom grounded prompt using the configured provider.

        Returns ``(text, used_provider)`` and falls back to ``fallback_text`` with
        ``"extractive"`` if the configured LLM backend is unavailable or returns empty output.
        """

        provider = self.config.llm_provider.lower()
        if provider == "openai":
            try:
                from openai import OpenAI  # type: ignore

                client = OpenAI(api_key=self.config.openai_api_key, base_url=self.config.openai_base_url or None)
                response = client.responses.create(
                    model=self.config.llm_model,
                    input=prompt,
                    temperature=self.config.llm_temperature,
                )
                text = (response.output_text or "").strip()
                if text:
                    return text, "openai"
            except Exception:
                return fallback_text, "extractive"
        if provider == "ollama":
            try:
                import ollama  # type: ignore

                base_url = (self.config.ollama_base_url or "").strip().rstrip("/")
                if base_url and base_url != "http://localhost:11434" and hasattr(ollama, "Client"):
                    client = ollama.Client(host=base_url)
                    response = client.generate(model=self.config.llm_model, prompt=prompt)
                else:
                    response = ollama.generate(model=self.config.llm_model, prompt=prompt)
                raw_response = response.get("response") if hasattr(response, "get") else getattr(response, "response", "")
                text = (str(raw_response) if raw_response is not None else "").strip()
                if text:
                    return text, "ollama"
                logger.warning(
                    "Ollama returned an empty response (model=%s, prompt_chars=%d); falling back to extractive mode.",
                    self.config.llm_model,
                    len(prompt),
                )
            except Exception as exc:
                logger.warning(
                    "Ollama generation failed (model=%s, prompt_chars=%d): %s; falling back to extractive mode.",
                    self.config.llm_model,
                    len(prompt),
                    exc,
                )
                return fallback_text, "extractive"
        return fallback_text, "extractive"

    def _build_prompt(self, question: str, chunks: list[tuple[ChunkRecord, float]], conversation_context: str) -> str:
        context = []
        for idx, (chunk, _) in enumerate(chunks, start=1):
            context.append(
                f"[{idx}] source={chunk.source_filename}; chunk_id={chunk.chunk_id}; page={chunk.page_number}\n{chunk.text}"
            )
        conversation_block = f"\n\nConversation Context:\n{conversation_context}" if conversation_context else ""
        return (
            "Answer the question using only the retrieved context. "
            "If the answer is not supported by the context, say so clearly. "
            "Cite every important statement using [n] notation.\n\n"
            f"Question: {question}{conversation_block}\n\nRetrieved Context:\n" + "\n\n".join(context)
        )

    def _generate_openai(self, question: str, chunks: list[tuple[ChunkRecord, float]], conversation_context: str) -> str:
        from openai import OpenAI  # type: ignore

        client = OpenAI(api_key=self.config.openai_api_key, base_url=self.config.openai_base_url or None)
        prompt = self._build_prompt(question, chunks, conversation_context)
        response = client.responses.create(
            model=self.config.llm_model,
            input=prompt,
            temperature=self.config.llm_temperature,
        )
        return response.output_text.strip()

    def _stream_openai(
        self, question: str, chunks: list[tuple[ChunkRecord, float]], conversation_context: str
    ) -> Iterable[str]:
        try:
            from openai import OpenAI  # type: ignore

            client = OpenAI(api_key=self.config.openai_api_key, base_url=self.config.openai_base_url or None)
            prompt = self._build_prompt(question, chunks, conversation_context)
            stream = client.responses.create(
                model=self.config.llm_model,
                input=prompt,
                temperature=self.config.llm_temperature,
                stream=True,
            )
            for event in stream:
                if getattr(event, "type", "") == "response.output_text.delta":
                    delta = getattr(event, "delta", "")
                    if delta:
                        yield str(delta)
            return
        except Exception:
            yield from self._stream_extractive(question, chunks, conversation_context)

    def _generate_ollama(self, question: str, chunks: list[tuple[ChunkRecord, float]], conversation_context: str) -> str:
        try:
            import ollama  # type: ignore

            prompt = self._build_prompt(question, chunks, conversation_context)
            response = ollama.generate(model=self.config.llm_model, prompt=prompt)
            return str(response["response"]).strip()
        except Exception:
            return self._generate_extractive(question, chunks, conversation_context)

    def _stream_ollama(
        self, question: str, chunks: list[tuple[ChunkRecord, float]], conversation_context: str
    ) -> Iterable[str]:
        try:
            import ollama  # type: ignore

            prompt = self._build_prompt(question, chunks, conversation_context)
            for event in ollama.generate(model=self.config.llm_model, prompt=prompt, stream=True):
                delta = str(event.get("response", ""))
                if delta:
                    yield delta
            return
        except Exception:
            yield from self._stream_extractive(question, chunks, conversation_context)

    def _generate_extractive(
        self, question: str, chunks: list[tuple[ChunkRecord, float]], conversation_context: str = ""
    ) -> str:
        if not chunks:
            return "I could not find evidence in the indexed corpus to answer that question."

        statements: list[str] = []
        for idx, (chunk, _) in enumerate(chunks[: self.config.max_context_chunks], start=1):
            sentence = " ".join(chunk.text.split())[:260].strip()
            if sentence and not sentence.endswith("."):
                sentence += "."
            statements.append(f"{sentence} [{idx}]")

        preface = "Based only on the retrieved evidence, "
        if conversation_context:
            preface = "Based on the retrieved evidence and the conversation context, "
        body = " ".join(statements)
        if not body:
            body = "I could not find enough grounded context to answer confidently."
        return preface + body

    def _stream_extractive(
        self, question: str, chunks: list[tuple[ChunkRecord, float]], conversation_context: str = ""
    ) -> Iterable[str]:
        answer = self._generate_extractive(question, chunks, conversation_context)
        for token in answer.split():
            yield token + " "
