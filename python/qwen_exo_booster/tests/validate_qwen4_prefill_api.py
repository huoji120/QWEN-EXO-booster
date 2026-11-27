"""Record/compare isolated native /generate outputs; never starts/stops a server.

Run once against eager, then against candidate with the SAME profile/settings.
Synthetic benign token sequences cover exact buckets, tail fallback, shared
prefixes/chunks, repeated requests and concurrent eager fallback. State-level
KV/GDN equality still requires an instrumented full-model acceptance run.
"""
import argparse
import concurrent.futures
import json
import math
import os
import time
import urllib.request
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--reference", type=Path)
    p.add_argument("--logprob-atol", type=float, default=0.002)
    args = p.parse_args()
    headers = {"Content-Type": "application/json"}
    if os.environ.get("PREFILL_TEST_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["PREFILL_TEST_API_KEY"]

    def request(item):
        name, ids = item
        body = {"input_ids": ids, "sampling_params": {"temperature": 0, "max_new_tokens": 16},
                "return_logprob": True, "logprob_start_len": 0}
        start = time.monotonic()
        req = urllib.request.Request(args.url.rstrip("/") + "/generate", data=json.dumps(body).encode(), headers=headers)
        with urllib.request.urlopen(req, timeout=1800) as response:
            data = json.load(response)
        return {"name": name, "input_ids": ids, "seconds": time.monotonic() - start, "response": data}

    # Fixed valid low vocabulary IDs; no training/dataset content is accessed.
    base = [100 + i % 31 for i in range(3072)]
    cases = [("bucket128", base[:128]), ("bucket512", base[:512]),
             ("bucket1024", base[:1024]), ("chunk2048", base[:2048]),
             ("prefix3072", base), ("tail1025", base[:1025]),
             ("repeat1024", base[:1024]), ("other-slot", [150 + i % 23 for i in range(512)])]
    results = [request(case) for case in cases]
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
        results.extend(executor.map(request, [("concurrent" + str(i), [200 + i] * (512 + i)) for i in range(3)]))
    args.output.write_text(json.dumps({"results": results}, indent=2))
    if args.reference:
        reference = json.loads(args.reference.read_text())["results"]
        if len(reference) != len(results):
            raise AssertionError("reference case count mismatch")
        for old, new in zip(reference, results):
            assert old["name"] == new["name"] and old["input_ids"] == new["input_ids"]
            a, b = old["response"], new["response"]
            assert a["text"] == b["text"], new["name"] + ": greedy text mismatch"
            for field in ("input_token_logprobs", "output_token_logprobs"):
                x, y = a["meta_info"].get(field), b["meta_info"].get(field)
                assert x is not None and y is not None, "missing real logprobs"
                assert len(x) == len(y), new["name"] + ": logprob length mismatch"
                for left, right in zip(x, y):
                    assert left[1] == right[1], new["name"] + ": token mismatch"
                    if left[0] is None or right[0] is None:
                        assert left[0] is right[0]
                    else:
                        assert math.isfinite(left[0]) and math.isfinite(right[0])
                        assert abs(left[0] - right[0]) <= args.logprob_atol, new["name"] + ": logprob mismatch"
        print("Greedy/logprob comparison passed; graph usage and KV/GDN state NOT certified.")
    else:
        print("Recorded baseline; no equivalence or speedup claim.")


if __name__ == "__main__":
    main()
