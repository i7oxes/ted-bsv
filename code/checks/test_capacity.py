from math import floor
from pathlib import Path

import pytest

from ted_bsv.capacity import Design, enrolment, planning_table, read_scenarios
from ted_bsv.table6 import planning_input

TABLE = Path("code/design/planning.csv")
PUBLISHED = [
    (728, 520, 728, 31),
    (1078, 520, 1078, 45),
    (1208, 520, 1208, 51),
    (728, 814, 814, 34),
    (728, 814, 814, 34),
    (728, 750, 750, 32),
    (918, 520, 918, 39),
    (1194, 520, 1194, 50),
]


@pytest.mark.parametrize("index,expected", enumerate(PUBLISHED))
def test_table_six(index, expected):
    row = enrolment(read_scenarios(TABLE)[index], Design())
    assert tuple(row[k] for k in ("event", "reduction", "total", "months")) == expected
    minimum = max(row["assessable_event_per_arm"], row["assessable_reduction_per_arm"])
    n = row["total"] // 2
    assert floor(n * 0.90) >= minimum > floor((n - 1) * 0.90)


def test_proposition():
    result = planning_table(TABLE)
    assert result["capacity"] == {
        "available": 768,
        "per_arm": 384,
        "assessable_per_arm": 345,
    }
    assert result["feasible"] == 2
    assert result["bounds"]["joint_power_lower"] == pytest.approx(0.90)
    base = enrolment(read_scenarios(TABLE)[0], Design(monthly_rate=1))
    assert base["months"] == 61
    assert base["assessable_event_per_arm"] == 327
    assert base["assessable_reduction_per_arm"] == 234


def test_registered_inputs():
    source = planning_input(None, None)
    inventory = source.provenance
    assert inventory["table"] == 6
    assert inventory["page"] == 15
    assert inventory["participant_level"] is False
    assert inventory["rows"] == len(source.scenarios) == len(PUBLISHED)
    base = source.scenarios[0]
    assert (base.control, base.assisted) == (0.3, 0.18)
    assert (base.margin, base.sd, base.difference) == (0.5, 1.5, 0.0)
    assert source.scenarios[4].difference == -0.1
    assert [s.scenario for s in source.scenarios if s.margin + s.difference == 0.4] == [
        "Tighter margin",
        "Less reduction",
    ]
