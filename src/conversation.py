from __future__ import annotations

from uuid import uuid4

from models import ConversationState, ConversationTurn


class ConversationManager:
    """In-memory conversation memory with lightweight summary compaction."""

    def __init__(self, max_turns: int = 4) -> None:
        self.max_turns = max_turns
        self._conversations: dict[str, ConversationState] = {}

    def get_or_create(self, conversation_id: str | None = None) -> ConversationState:
        if conversation_id and conversation_id in self._conversations:
            return self._conversations[conversation_id]
        new_id = conversation_id or str(uuid4())
        state = ConversationState(conversation_id=new_id)
        self._conversations[new_id] = state
        return state

    def append_turn(
        self,
        conversation_id: str,
        question: str,
        answer: str,
        citations: list[dict],
    ) -> ConversationState:
        state = self.get_or_create(conversation_id)
        state.turns.append(ConversationTurn(question=question, answer=answer, citations=citations))
        if len(state.turns) > self.max_turns:
            archived = state.turns[:-self.max_turns]
            state.turns = state.turns[-self.max_turns :]
            state.summary = self._summarize(state.summary, archived)
        return state

    def get(self, conversation_id: str) -> ConversationState | None:
        return self._conversations.get(conversation_id)

    def delete(self, conversation_id: str) -> bool:
        return self._conversations.pop(conversation_id, None) is not None

    def build_context(self, conversation_id: str | None) -> str:
        if not conversation_id:
            return ""
        state = self._conversations.get(conversation_id)
        if state is None:
            return ""
        parts: list[str] = []
        if state.summary:
            parts.append(f"Conversation summary:\n{state.summary}")
        if state.turns:
            recent = []
            for turn in state.turns[-2:]:
                recent.append(f"User: {turn.question}\nAssistant: {turn.answer}")
            parts.append("Recent turns:\n" + "\n\n".join(recent))
        return "\n\n".join(parts)

    def _summarize(self, existing_summary: str, turns: list[ConversationTurn]) -> str:
        snippets: list[str] = []
        if existing_summary:
            snippets.append(existing_summary)
        for turn in turns:
            snippets.append(
                f"Q: {' '.join(turn.question.split())[:120]} | A: {' '.join(turn.answer.split())[:180]}"
            )
        return "\n".join(snippets[-6:])
