import hashlib
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bundle_payload_identity import payload_collection_sha256


def payload(path, role="prog", size=16, sha="a" * 64, **extra):
    return {"role": role, "path": path, "byte_size": size, "sha256": sha, **extra}


class PayloadCollectionSha256(unittest.TestCase):
    def test_order_of_the_input_list_does_not_change_the_identity(self):
        a, b = payload("b/one"), payload("a/two")
        self.assertEqual(payload_collection_sha256([a, b]), payload_collection_sha256([b, a]))

    def test_only_the_four_identity_fields_participate(self):
        p = payload("x/one", note="extra", blob=b"\x00".hex())
        self.assertEqual(payload_collection_sha256([p]), payload_collection_sha256([payload("x/one")]))

    def test_a_changed_field_changes_the_identity(self):
        base = payload("x/one")
        for changed in (payload("x/two"), payload("x/one", role="data"),
                        payload("x/one", size=17), payload("x/one", sha="b" * 64)):
            self.assertNotEqual(payload_collection_sha256([base]), payload_collection_sha256([changed]))

    def test_known_answer(self):
        records = [{"role": "prog", "path": "x/one", "byte_size": 16, "sha256": "a" * 64}]
        want = hashlib.sha256(
            json.dumps(records, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
        ).hexdigest()
        self.assertEqual(payload_collection_sha256([payload("x/one")]), want)


if __name__ == "__main__":
    unittest.main()
