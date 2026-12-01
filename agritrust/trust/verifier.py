"""Evidence Support Verifier (Trust Layer A).
Computes entailment and contradiction scores for candidate claims against retrieved chunks.
"""

from typing import List, Dict, Any, Tuple, Optional
import logging
import re
from pathlib import Path
import numpy as np

logger = logging.getLogger("agritrust.trust.verifier")


class EvidenceVerifier:
    """Evaluates NLI entailment of generated claims against retrieved evidence chunks."""

    def __init__(
        self,
        model_name: str = "cross-encoder/nli-deberta-v3-small",
        cache_dir: str = ".cache/nli",
        entailment_threshold: float = 0.50,
        contradiction_threshold: float = 0.55,
    ):
        self.model_name = model_name
        self.cache_dir = Path(cache_dir)
        self.entailment_threshold = entailment_threshold
        self.contradiction_threshold = contradiction_threshold

        self.model = None
        self.nli_label_indices = None
        self._load_model()

    def _load_model(self) -> None:
        """Load CrossEncoder if available, otherwise prepare fast deterministic fallback."""
        import os
        use_offline = os.environ.get("OFFLINE_MODE") == "1" or os.environ.get("LLM_PROVIDER") == "mock"
        if not use_offline:
            try:
                from sentence_transformers import CrossEncoder
                logger.info(f"Loading CrossEncoder NLI model {self.model_name}...")
                self.model = CrossEncoder(self.model_name, max_length=512)
                labels = self.model.model.config.id2label
                label_indices = {
                    str(label).strip().lower(): int(index)
                    for index, label in labels.items()
                }
                contradiction_idx = next(
                    (index for label, index in label_indices.items() if "contradiction" in label),
                    None,
                )
                entailment_idx = next(
                    (index for label, index in label_indices.items() if "entailment" in label),
                    None,
                )
                neutral_idx = next(
                    (index for label, index in label_indices.items() if "neutral" in label),
                    None,
                )
                if None in (contradiction_idx, neutral_idx, entailment_idx):
                    raise ValueError(f"NLI model has unsupported label mapping: {labels}")
                self.nli_label_indices = (
                    contradiction_idx,
                    neutral_idx,
                    entailment_idx,
                )
            except Exception as e:
                logger.info(f"CrossEncoder offline or unavailable ({e}). Using deterministic lexical-semantic NLI evaluator.")
                self.model = None
                self.nli_label_indices = None
        else:
            self.model = None

    def _predict_nli_pair(self, premise: str, hypothesis: str) -> Tuple[float, float, float]:
        """Predict (contradiction, neutral, entailment) probabilities for a (premise, hypothesis) pair."""
        if self.model is not None:
            try:
                # CrossEncoder typically outputs 3 logits: [contradiction, neutral, entailment] or similar
                logits = self.model.predict([(premise, hypothesis)])[0]
                exp_logits = np.exp(logits - np.max(logits))
                probs = exp_logits / np.sum(exp_logits)
                if len(probs) == 3 and self.nli_label_indices is not None:
                    contradiction_idx, neutral_idx, entailment_idx = self.nli_label_indices
                    return (
                        float(probs[contradiction_idx]),
                        float(probs[neutral_idx]),
                        float(probs[entailment_idx]),
                    )
            except Exception as e:
                logger.warning(f"CrossEncoder inference failed: {e}. Using fallback.")

        # Deterministic semantic-lexical fallback
        prem_lower = premise.lower()
        hypo_lower = hypothesis.lower()

        # Check explicit negation / contradiction signals
        negation_pattern = r"\b(?:not|never|avoid|without|prohibited|cannot|no)\b"
        has_prem_neg = re.search(negation_pattern, prem_lower) is not None
        has_hypo_neg = re.search(negation_pattern, hypo_lower) is not None

        prem_words = set(w.strip(".,;:?!()") for w in prem_lower.split() if len(w) > 3)
        hypo_words = set(w.strip(".,;:?!()") for w in hypo_lower.split() if len(w) > 3)

        if not hypo_words:
            return 0.1, 0.8, 0.1

        overlap = len(prem_words.intersection(hypo_words)) / len(hypo_words)

        if has_prem_neg != has_hypo_neg and overlap > 0.4:
            # Likely contradiction
            p_contra = min(0.92, 0.5 + overlap * 0.4)
            p_entail = 0.05
            p_neutral = 1.0 - (p_contra + p_entail)
            return p_contra, p_neutral, p_entail

        # Entailment probability proportional to semantic overlap
        p_entail = min(0.96, overlap * 1.1)
        p_contra = 0.05 if overlap > 0.3 else 0.1
        p_neutral = max(0.0, 1.0 - (p_entail + p_contra))
        return p_contra, p_neutral, p_entail

    def verify_claims(
        self,
        claims: List[str],
        retrieved_chunks: List[Dict[str, Any]]
    ) -> Tuple[List[Dict[str, Any]], float, float]:
        """Verify each claim against retrieved evidence chunks.
        Returns:
            - claim_verifications: list of per-claim verification results
            - ESS: Evidence Support Score (mean support score across claims)
            - coverage: fraction of claims supported
        """
        if not claims:
            return [], 0.0, 0.0

        if not retrieved_chunks:
            # All unsupported if no evidence chunks available
            verifications = [
                {
                    "claim": claim,
                    "label": "unsupported",
                    "support_score": 0.0,
                    "contradiction_score": 0.0,
                    "best_chunk_id": None,
                    "best_chunk_text": None,
                }
                for claim in claims
            ]
            return verifications, 0.0, 0.0

        verifications = []
        supported_count = 0
        total_support = 0.0

        for claim in claims:
            best_entailment = 0.0
            worst_contradiction = 0.0
            best_chunk_id = None
            best_chunk_text = None
            claim_words = {
                word.strip(".,;:?!()[]'\"").lower()
                for word in claim.split()
                if len(word.strip(".,;:?!()[]'\"")) > 3
            }

            for chk in retrieved_chunks:
                chunk_text = chk.get("text", "")
                sentences = [
                    sentence.strip()
                    for sentence in re.split(r"(?<=[.!?;])\s+", chunk_text)
                    if sentence.strip()
                ] or [chunk_text]

                sentence_matches = []
                for sentence in sentences:
                    sentence_words = {
                        word.strip(".,;:?!()[]'\"").lower()
                        for word in sentence.split()
                        if len(word.strip(".,;:?!()[]'\"")) > 3
                    }
                    overlap = len(claim_words.intersection(sentence_words))
                    if (
                        overlap >= 2
                        and claim_words
                        and overlap / len(claim_words) >= 0.15
                    ):
                        sentence_matches.append((overlap, sentence))
                relevant_sentences = [
                    sentence
                    for _, sentence in sorted(sentence_matches, reverse=True)[:3]
                ]

                for premise in relevant_sentences:
                    p_contra, _, p_entail = self._predict_nli_pair(premise, claim)

                    if p_entail > best_entailment:
                        best_entailment = p_entail
                        best_chunk_id = chk.get("chunk_id")
                        best_chunk_text = premise[:200] + "..."

                    if p_contra > worst_contradiction:
                        worst_contradiction = p_contra

            # Determine label
            if worst_contradiction >= self.contradiction_threshold and worst_contradiction > best_entailment:
                label = "contradicted"
            elif best_entailment >= self.entailment_threshold:
                label = "supported"
                supported_count += 1
            else:
                label = "unsupported"

            total_support += best_entailment

            verifications.append({
                "claim": claim,
                "label": label,
                "support_score": round(best_entailment, 4),
                "contradiction_score": round(worst_contradiction, 4),
                "best_chunk_id": best_chunk_id,
                "best_chunk_text": best_chunk_text,
            })

        num_claims = len(claims)
        ess = round(total_support / num_claims, 4) if num_claims > 0 else 0.0
        coverage = round(supported_count / num_claims, 4) if num_claims > 0 else 0.0

        return verifications, ess, coverage
