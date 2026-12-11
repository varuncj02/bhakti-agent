"""ProfileEmbedder: replaces custom_llm_embedder.py.

- For verses: serves stored calibrated probability sparse vectors (never re-computed at query time).
- For queries: converts a user question into a conservative TargetProfile and weighted sparse query vector.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from profile_embed.llm_gemini import CostLedger, generate_structured_sync
from profile_embed.models import QuestionBank, TargetPick, TargetProfile
from profile_embed.prompts import build_target_profile_system_instruction
from profile_embed.retrieval import ProfileWeights, query_sparse_vector, verse_sparse_vector
from profile_embed.schemas import build_target_profile_schema


class ProfileEmbedder:
    """Unified verse/query sparse profile embedder backed by Gemini + calibrated posteriors."""

    def __init__(
        self,
        bank: QuestionBank,
        weights: ProfileWeights,
        *,
        query_model: str = "gemini-3-flash-preview",
        ledger: CostLedger | None = None,
    ) -> None:
        self.bank = bank
        self.weights = weights
        self.query_model = query_model
        self.ledger = ledger
        self._call_groups = bank.pack_into_call_groups(max_per_call=20)
        self._group_prompts = [
            build_target_profile_system_instruction(grp) for grp in self._call_groups
        ]
        self._group_schemas = [
            build_target_profile_schema(grp, model_name=f"TargetGroup{i}")
            for i, grp in enumerate(self._call_groups)
        ]

    def embed_verse(
        self,
        verse_posteriors: dict[str, dict[str, float]],
        min_prob: float = 0.02,
    ) -> tuple[list[int], list[float]]:
        """Return the unweighted sparse vector of stored verse probabilities."""
        return verse_sparse_vector(self.bank, verse_posteriors, min_prob=min_prob)

    def predict_target_profile(self, query: str) -> TargetProfile:
        """Run parallel Gemini 3 Flash calls (~3 groups) to map a user question to a TargetProfile."""

        def _call_one(idx: int) -> list[TargetPick]:
            parsed = generate_structured_sync(
                model=self.query_model,
                system_instruction=self._group_prompts[idx],
                user_prompt=f"User question: {query}",
                response_schema=self._group_schemas[idx],
                thinking_level="LOW",
                ledger=self.ledger,
                stage="query_target_profile",
            )
            picks: list[TargetPick] = []
            for q in self._call_groups[idx]:
                item = getattr(parsed, q.qid)
                if item.option != "unspecified" and item.priority != "none":
                    strength = 1.0 if item.priority == "required" else 0.5
                    picks.append(
                        TargetPick(
                            qid=q.qid,
                            option=item.option,
                            strength=strength,
                            priority=item.priority,
                        )
                    )
            return picks

        all_picks: list[TargetPick] = []
        with ThreadPoolExecutor(max_workers=len(self._call_groups) or 1) as ex:
            for grp_picks in ex.map(_call_one, range(len(self._call_groups))):
                all_picks.extend(grp_picks)
        return TargetProfile(query=query, picks=all_picks)

    def embed_query(self, query: str) -> tuple[TargetProfile, list[int], list[float]]:
        """Predict TargetProfile and return `(target_profile, sparse_indices, sparse_values)`."""
        target = self.predict_target_profile(query)
        indices, values = query_sparse_vector(self.bank, target, self.weights)
        return target, indices, values
