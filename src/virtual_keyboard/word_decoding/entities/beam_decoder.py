"""2D anisotropic Gaussian + finger/hand prior Trie beam-search word decoder."""

from __future__ import annotations

import heapq
import math
from collections.abc import Sequence
from dataclasses import dataclass, field

from virtual_keyboard.keyboard_layout.api import (
    ExpectedFinger,
    ExpectedHand,
    KeyboardLayout,
    KeySpec,
)
from virtual_keyboard.word_decoding.api.contracts import (
    DecodedCandidate,
    DecoderConfig,
    LexiconEntry,
    TapObservation,
)

_PARTIAL_EXTRA_CHAR_PENALTY = 0.15


@dataclass(slots=True)
class _TrieNode:
    children: dict[str, _TrieNode] = field(default_factory=dict)
    word: str | None = None
    zipf: float = 0.0
    lengths: int = 0
    max_zipf: float = 0.0


class SpatialBeamWordDecoder:
    """Probabilistic beam-search decoder over a prefix Trie with length bitmasks."""

    def __init__(
        self,
        *,
        config: DecoderConfig,
        layout: KeyboardLayout,
        entries: Sequence[LexiconEntry],
        lexicon_name: str,
    ) -> None:
        self._config = config
        self._lexicon_name = lexicon_name
        self._alpha_keys: dict[str, KeySpec] = {
            key.char.lower(): key for key in layout.alpha_keys()
        }
        if not self._alpha_keys:
            raise ValueError(f"KeyboardLayout '{layout.name}' defines no alpha keys")

        dedup: dict[str, float] = {}
        for entry in entries:
            if not all(ch in self._alpha_keys for ch in entry.word):
                continue
            prev = dedup.get(entry.word)
            if prev is None or entry.zipf > prev:
                dedup[entry.word] = entry.zipf

        self._lexicon_size = len(dedup)
        self._root = _TrieNode()
        for word, zipf in dedup.items():
            bit = 1 << len(word)
            node = self._root
            node.lengths |= bit
            if zipf > node.max_zipf:
                node.max_zipf = zipf
            for ch in word:
                child = node.children.get(ch)
                if child is None:
                    child = _TrieNode()
                    node.children[ch] = child
                node = child
                node.lengths |= bit
                if zipf > node.max_zipf:
                    node.max_zipf = zipf
            node.word = word
            node.zipf = zipf

    @property
    def config(self) -> DecoderConfig:
        return self._config

    @property
    def lexicon_name(self) -> str:
        return self._lexicon_name

    @property
    def lexicon_size(self) -> int:
        return self._lexicon_size

    def _tap_emissions(self, tap: TapObservation) -> dict[str, float]:
        cfg = self._config
        inv_sx = 1.0 / cfg.sigma_x
        inv_sy = 1.0 / cfg.sigma_y
        scores: dict[str, float] = {}
        for ch, key in self._alpha_keys.items():
            dx = (tap.x - key.rect.center_x) * inv_sx
            dy = (tap.y - key.rect.center_y) * inv_sy
            spatial = -0.5 * (dx * dx + dy * dy)
            prior_adj = 0.0
            if (
                tap.hand is not None
                and key.expected_hand != ExpectedHand.EITHER
                and tap.hand != key.expected_hand
            ):
                prior_adj -= cfg.hand_mismatch_penalty
            if (
                tap.finger is not None
                and key.expected_finger != ExpectedFinger.ANY
                and tap.finger == key.expected_finger
                and (
                    tap.hand is None
                    or key.expected_hand == ExpectedHand.EITHER
                    or tap.hand == key.expected_hand
                )
            ):
                prior_adj += cfg.finger_bonus
            scores[ch] = tap.confidence * (spatial + prior_adj)
        return scores

    def _raw_fallback(self, emissions: Sequence[dict[str, float]]) -> list[DecodedCandidate]:
        chars: list[str] = []
        total_spatial = 0.0
        for row in emissions:
            best_ch, best_score = max(row.items(), key=lambda item: (item[1], item[0]))
            chars.append(best_ch)
            total_spatial += best_score
        return [
            DecodedCandidate(
                word="".join(chars),
                score=total_spatial,
                probability=1.0,
                spatial_score=total_spatial,
                prior_score=0.0,
            )
        ]

    def _collect_completions(
        self,
        start_node: _TrieNode,
        base_len: int,
        spatial_acc: float,
        limit: int,
        best_by_word: dict[str, tuple[float, float, float]],
    ) -> None:
        cfg = self._config
        counter = 0
        # Min-heap ordered by (-max_zipf, depth, counter) so high-frequency completions emerge first
        heap: list[tuple[float, int, int, _TrieNode]] = [
            (-start_node.max_zipf, base_len, counter, start_node)
        ]
        found = 0
        while heap and found < limit:
            _, depth, _, node = heapq.heappop(heap)
            if node.word is not None:
                extra = depth - base_len
                prior_score = cfg.prior_weight * node.zipf - _PARTIAL_EXTRA_CHAR_PENALTY * extra
                total_score = spatial_acc + prior_score
                prev = best_by_word.get(node.word)
                if prev is None or total_score > prev[0]:
                    best_by_word[node.word] = (total_score, spatial_acc, prior_score)
                found += 1
                if found >= limit:
                    break
            for child in node.children.values():
                counter += 1
                heapq.heappush(heap, (-child.max_zipf, depth + 1, counter, child))

    def _finalize(
        self,
        scored: dict[str, tuple[float, float, float]],
        emissions: Sequence[dict[str, float]],
        top_k: int,
    ) -> list[DecodedCandidate]:
        if not scored:
            if self._config.include_raw_fallback:
                return self._raw_fallback(emissions)
            return []

        ordered = sorted(
            scored.items(),
            key=lambda item: (item[1][0], item[1][2], item[0]),
            reverse=True,
        )
        max_score = ordered[0][1][0]
        exp_scores = [math.exp(item[1][0] - max_score) for item in ordered]
        denom = sum(exp_scores)

        candidates: list[DecodedCandidate] = []
        for (word, (total_score, spatial_score, prior_score)), weight in zip(
            ordered[:top_k], exp_scores[:top_k], strict=True
        ):
            prob = weight / denom if denom > 0.0 else 0.0
            prob = min(1.0, max(0.0, prob))
            candidates.append(
                DecodedCandidate(
                    word=word,
                    score=total_score,
                    probability=prob,
                    spatial_score=spatial_score,
                    prior_score=prior_score,
                )
            )
        return candidates

    def decode(
        self,
        taps: Sequence[TapObservation],
        *,
        top_k: int | None = None,
        partial: bool = False,
    ) -> list[DecodedCandidate]:
        k = self._config.top_k if top_k is None else top_k
        if k < 1:
            raise ValueError(f"top_k must be >= 1, got {k}")
        if not taps:
            return []

        emissions = [self._tap_emissions(tap) for tap in taps]
        cfg = self._config
        n = len(taps)
        beam_width = cfg.beam_width
        prior_w = cfg.prior_weight

        if not partial:
            target_bit = 1 << n
            if not (self._root.lengths & target_bit):
                return self._raw_fallback(emissions) if cfg.include_raw_fallback else []

            beam: list[tuple[float, _TrieNode]] = [(0.0, self._root)]
            for step_scores in emissions:
                # Each Trie node represents a unique prefix path, so no dedup is needed.
                next_states: list[tuple[float, float, str, _TrieNode]] = []
                for spatial_acc, node in beam:
                    for ch, child in node.children.items():
                        if not (child.lengths & target_bit):
                            continue
                        next_spatial = spatial_acc + step_scores[ch]
                        heuristic = next_spatial + prior_w * child.max_zipf
                        next_states.append((heuristic, next_spatial, ch, child))
                if not next_states:
                    beam = []
                    break
                next_states.sort(key=lambda s: (s[0], s[1], s[2]), reverse=True)
                beam = [(s[1], s[3]) for s in next_states[:beam_width]]

            scored: dict[str, tuple[float, float, float]] = {}
            for spatial_acc, node in beam:
                if node.word is not None:
                    prior_score = prior_w * node.zipf
                    total_score = spatial_acc + prior_score
                    prev = scored.get(node.word)
                    if prev is None or total_score > prev[0]:
                        scored[node.word] = (total_score, spatial_acc, prior_score)
            return self._finalize(scored, emissions, k)

        # Partial prefix completion mode
        beam = [(0.0, self._root)]
        for step_scores in emissions:
            next_states = []
            for spatial_acc, node in beam:
                for ch, child in node.children.items():
                    next_spatial = spatial_acc + step_scores[ch]
                    heuristic = next_spatial + prior_w * child.max_zipf
                    next_states.append((heuristic, next_spatial, ch, child))
            if not next_states:
                beam = []
                break
            next_states.sort(key=lambda s: (s[0], s[1], s[2]), reverse=True)
            beam = [(s[1], s[3]) for s in next_states[:beam_width]]

        scored = {}
        completion_limit = max(k * 2, 6)
        for spatial_acc, node in beam:
            self._collect_completions(node, n, spatial_acc, completion_limit, scored)
        return self._finalize(scored, emissions, k)
