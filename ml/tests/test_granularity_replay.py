import numpy as np

from ml.granularity_replay import count_workload, entity_workload


def test_layouts_keep_identical_crud_bytes_and_primary_homes():
    rows = entity_workload(42, windows=16, payload_bytes=128)
    assert rows == entity_workload(42, windows=16, payload_bytes=128)
    assert rows != entity_workload(43, windows=16, payload_bytes=128)
    counts = [count_workload(rows, buckets, 16) for buckets in (20, 80)]
    np.testing.assert_array_equal(counts[1].reshape(16, 4, 20, 2).sum(axis=1), counts[0])
    assert all((row["key"] % 20) % 5 == (row["key"] % 80) % 5 for row in rows)
    assert {row["operation"] for row in rows} == {"CREATE", "UPDATE", "DELETE", "GET", "WINDOW"}
