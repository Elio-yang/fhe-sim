"""experiments/table2_sizes.py reproduces the PLAN 2.4 worked-sizes table."""

import csv
import json

from experiments import table2_sizes


def test_table2_matches_plan(tmp_path, capsys):
    table2_sizes.main(["--out", str(tmp_path)])
    rows = {r["op"]: r for r in csv.DictReader(open(tmp_path / "table2.csv"))}
    # PLAN 2.4, column "Chunk m at P = 2 / 4 / 8".
    assert [rows["bcast_ks"][f"m_P{P}"] for P in (2, 4, 8)] == ["26", "13", "7"]
    assert [rows["agg_ks"][f"m_P{P}"] for P in (2, 4, 8)] == ["52", "26", "14"]
    assert [rows["rescale"][f"m_P{P}"] for P in (2, 4, 8)] == ["2", "2", "2"]
    # PLAN 2.4, ring traffic per GPU at P = 8, and the switch-feature column.
    b, a, r = rows["bcast_ks"], rows["agg_ks"], rows["rescale"]
    assert (b["ring_send_limbs_per_gpu"], b["ring_send_MiB_per_gpu"]) == ("49", "12.25")
    assert (b["switch_send_limbs_max_gpu"], b["switch_send_MiB_max_gpu"]) == (
        "7",
        "1.75",
    )
    assert (a["ring_recv_MiB_per_gpu"], a["ring_steps"]) == ("24.5", "7")
    assert (a["switch_recv_MiB_max_gpu"], a["switch_steps"]) == ("3.5", "1")
    assert (r["ring_send_MiB_per_gpu"], r["ring_zero_fraction"]) == ("3.5", "0.875")
    assert (r["switch_senders"], r["switch_send_limbs_max_gpu"]) == ("1", "2")
    for name in ("summary.json", "config.json", "command.txt"):
        assert (tmp_path / name).exists()
    assert (
        json.loads((tmp_path / "config.json").read_text())["cerium_params"]["L"] == 51
    )
