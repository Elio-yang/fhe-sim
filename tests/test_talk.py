"""Talk material (experiments/talk.py): the speaker table builds from the results."""

import pytest

from experiments import talk
from experiments.common import RESULTS


@pytest.mark.skipif(
    not (RESULTS / "suite_all" / "switch.csv").exists(),
    reason="needs results/suite_all",
)
def test_speaker_table_has_every_observation():
    rows = talk.speaker_rows()
    assert [r["observation"] for r in rows] == list(range(1, 18))
    assert all(r["value"] and r["source"] for r in rows)
    tex = talk.latex(rows)
    assert tex.count("\\\\") >= 18 and "\\toprule" in tex
