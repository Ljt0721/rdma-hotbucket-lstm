from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from ml.import_twitter_trace import parse_cluster


class TwitterImportTests(unittest.TestCase):
    def test_parser_rejects_invalid_rows_without_counting_them_as_requests(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "cluster999"
            path.write_text(
                "10,key-a,5,20,client,get,0\n"
                "11,key-b,5,30,client,set,60\n"
                "11,key-c,-1,30,client,get,0\n"
                "12,key-d,5,30,client,unknown,0\n"
                "9,key-e,5,30,client,get,0\n",
                encoding="utf-8",
            )

            gets, puts, _, summary = parse_cluster(
                path=path,
                bucket_count=4,
                node_count=2,
                window_seconds=30,
            )

            self.assertEqual(summary["total_rows"], 5)
            self.assertEqual(summary["accepted_rows"], 2)
            self.assertEqual(summary["rejected_rows"], 3)
            self.assertEqual(summary["operations"], {"get": 1, "set": 1})
            self.assertEqual(
                summary["rejected_rows_by_reason"],
                {
                    "non_positive_key_size": 1,
                    "unknown_operation": 1,
                    "timestamp_before_trace_start": 1,
                },
            )
            self.assertEqual(sum(int(window.sum()) for window in gets), 1)
            self.assertEqual(sum(int(window.sum()) for window in puts), 1)


if __name__ == "__main__":
    unittest.main()
