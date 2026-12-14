# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import re

import pytest
from lhotse import CutSet, MonoCut, SupervisionSegment
from lhotse.testing.dummies import dummy_cut
from lhotse.utils import fix_random_seed

from nemo.collections.common.data.lhotse.dataloader import _ConcatenateSpeakersTransform

_WORD_RE = re.compile(r"\w+")


def make_cut(unique_id: int, text: str) -> MonoCut:
    cut = dummy_cut(unique_id=unique_id, with_data=True, duration=1.0, recording_duration=1.0)
    cut.supervisions = [
        SupervisionSegment(id=f"sup-{unique_id}", recording_id=cut.recording_id, start=0.0, duration=1.0, text=text)
    ]
    return cut


def make_cuts(texts: list[str]) -> CutSet:
    return CutSet.from_cuts(make_cut(i, text) for i, text in enumerate(texts))


def junction_dups(cut) -> list[tuple[str, str]]:
    """Ordered junction violations: last word of an earlier supervision equal to the first word of a later one."""
    sups = sorted((s for s in cut.supervisions if s.text), key=lambda s: s.start)
    dups = []
    for prev, cur in zip(sups, sups[1:]):
        prev_words = _WORD_RE.findall(prev.text)
        cur_words = _WORD_RE.findall(cur.text)
        if prev_words and cur_words and prev_words[-1].casefold() == cur_words[0].casefold():
            dups.append((prev_words[-1], cur_words[0]))
    return dups


def speech_texts(cut) -> list[str]:
    return [s.text for s in sorted((s for s in cut.supervisions if s.text), key=lambda s: s.start)]


DISTINCT_TEXTS = [
    "un patient se presente",
    "la consultation dure",
    "nous prescrivons un traitement",
    "le bilan sanguin est normal",
    "la douleur a cesse",
    "il faut refaire un examen",
    "le medecin recommande du repos",
    "une ordonnance est etablie",
    "la tension est stable",
    "revenez dans une semaine",
]


def test_no_self_pairing():
    # prob=1.0: every cut must concat with a DIFFERENT cut; identical supervision texts mean a self-pair.
    cuts = make_cuts(DISTINCT_TEXTS)
    transform = _ConcatenateSpeakersTransform(prob=1.0, seed=42)
    output = transform(cuts)
    for cut in output:
        texts = speech_texts(cut)
        assert len(texts) == 2, f"expected 2 supervisions after concat, got {texts}"
        assert texts[0] != texts[1], f"self-paired cut: {texts}"
    assert len(output) == 10


def test_deterministic_with_same_seed():
    results = []
    for _ in range(2):
        cuts = make_cuts(DISTINCT_TEXTS)
        fix_random_seed(123)
        transform = _ConcatenateSpeakersTransform(prob=1.0, seed=42)
        results.append([(c.id, speech_texts(c)) for c in transform(cuts)])
    assert results[0] == results[1]


def test_boundary_guard_prevents_junction_dups():
    texts = ["alpha beta la"] * 5 + ["la gamma delta"] * 5
    guarded = _ConcatenateSpeakersTransform(prob=1.0, seed=7, gap_min_seconds=-0.5, gap_max_seconds=1.0)
    output = guarded(make_cuts(texts))
    for cut in output:
        assert junction_dups(cut) == [], f"junction dup survived the guard: {junction_dups(cut)}"

    # Same seed, guard off: the junction dup must be observable somewhere (regression contrast).
    unguarded = _ConcatenateSpeakersTransform(
        prob=1.0, seed=7, gap_min_seconds=-0.5, gap_max_seconds=1.0, avoid_boundary_dups=False
    )
    output = unguarded(make_cuts(texts))
    assert any(junction_dups(cut) for cut in output), "expected at least one junction dup with the guard disabled"


def test_boundary_guard_exhaustion_skips_concat():
    # The only candidate pool for the "alpha beta la" cut consists of colliding cuts -> no concat.
    cuts = make_cuts(["alpha beta la"] + ["la gamma delta"] * 4)
    transform = _ConcatenateSpeakersTransform(prob=1.0, seed=7)
    output = list(transform(cuts))
    assert len(output) == 5
    assert isinstance(output[0], MonoCut), "colliding-only candidates must leave the cut unchanged"
    for cut in output[1:]:
        assert not isinstance(cut, MonoCut), "non-colliding candidates must still concat at prob=1.0"


def test_gap_paths_preserved():
    # Positive gap: cut + noise + second -> 3 tracks. Negative gap: overlap -> 2 tracks.
    cuts = make_cuts(DISTINCT_TEXTS)
    transform = _ConcatenateSpeakersTransform(prob=1.0, seed=42, gap_min_seconds=0.5, gap_max_seconds=0.5)
    output = transform(make_cuts(DISTINCT_TEXTS))
    for cut in output:
        assert len(cut.tracks) == 3, f"expected cut+noise+second, got {len(cut.tracks)} tracks"
        assert cut.duration == pytest.approx(2.5)
    # Negative gap: pure overlap, no noise track.
    transform = _ConcatenateSpeakersTransform(prob=1.0, seed=42, gap_min_seconds=-0.3, gap_max_seconds=-0.3)
    output = transform(cuts)
    for cut in output:
        assert len(cut.tracks) == 2, f"expected overlap pair, got {len(cut.tracks)} tracks"
        assert cut.duration == pytest.approx(1.7)


def test_single_cut_unchanged():
    cuts = make_cuts(["only one cut here"])
    transform = _ConcatenateSpeakersTransform(prob=1.0, seed=42)
    output = list(transform(cuts))
    assert len(output) == 1
    assert isinstance(output[0], MonoCut)
    assert output[0].id == cuts[0].id


def test_textless_cuts_concat_unchanged():
    # Cuts without supervision text: the boundary guard is a no-op, concat must proceed.
    cuts = CutSet.from_cuts(
        dummy_cut(unique_id=i, with_data=True, duration=1.0, recording_duration=1.0) for i in range(4)
    )
    transform = _ConcatenateSpeakersTransform(prob=1.0, seed=42, gap_min_seconds=0.5, gap_max_seconds=0.5)
    output = list(transform(cuts))
    assert len(output) == 4
    for cut in output:
        assert not isinstance(cut, MonoCut), "textless cuts must still be concatenated"
        assert speech_texts(cut) == []


def test_duplicate_id_cuts_never_pair():
    # Two distinct objects sharing one id and one text: they must never concat with each other,
    # otherwise the output carries the same supervision text twice.
    first = make_cut(0, "alpha beta")
    twin = make_cut(0, "alpha beta")
    other = make_cut(1, "gamma delta")
    cuts = CutSet.from_cuts([first, twin, other])
    transform = _ConcatenateSpeakersTransform(prob=1.0, seed=42)
    output = list(transform(cuts))
    assert len(output) == 3
    for cut in output:
        texts = speech_texts(cut)
        if len(texts) == 2:
            assert texts[0] != texts[1], f"duplicate-id objects were paired: {texts}"
