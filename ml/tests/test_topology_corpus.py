import unittest

from ml.build_topology_corpus import parse_topology


class TopologyCorpusTests(unittest.TestCase):
    def test_topology_parser_accepts_colon_and_x(self) -> None:
        self.assertEqual(parse_topology("4:64"), (4, 64))
        self.assertEqual(parse_topology("8x128"), (8, 128))

    def test_topology_parser_rejects_too_few_nodes(self) -> None:
        with self.assertRaises(Exception):
            parse_topology("1:64")


if __name__ == "__main__":
    unittest.main()
