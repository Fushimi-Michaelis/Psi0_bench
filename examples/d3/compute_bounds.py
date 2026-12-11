"""Compute per-coordinate bounds from D3 LeRobot training episodes."""
import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def compute(roots):
    bounds = {}
    for root in roots:
        info = json.loads((root / "meta/info.json").read_text())
        if info["fps"] != 40:
            raise ValueError(f"Expected 40 Hz in {root}")
        episodes = (root / "meta/episodes.jsonl").read_text().splitlines()
        if not episodes:
            raise ValueError(f"No training episodes in {root}")
        for line in episodes:
            episode = json.loads(line)
            i = episode["episode_index"]
            path = root / info["data_path"].format(episode_index=i, episode_chunk=i // info["chunks_size"])
            parquet = pq.ParquetFile(path)
            if not episode["length"] or parquet.metadata.num_rows != episode["length"]:
                raise ValueError(f"Invalid episode length in {path}")
            for batch in parquet.iter_batches(columns=["observation.state", "action"], batch_size=4096):
                for key in batch.schema.names:
                    values = np.asarray(batch.column(key).to_pylist(), dtype=np.float32)
                    if values.shape != (batch.num_rows, 55) or not np.isfinite(values).all():
                        raise ValueError(f"Invalid {key} in {path}")
                    lo, hi = values.min(axis=0), values.max(axis=0)
                    if key in bounds:
                        lo = np.minimum(lo, bounds[key][0])
                        hi = np.maximum(hi, bounds[key][1])
                    bounds[key] = lo, hi
    return {key: {"min": lo.tolist(), "max": hi.tolist()} for key, (lo, hi) in bounds.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path, nargs="+")
    args = parser.parse_args()
    result = compute(args.train)
    output = args.train[0] / "meta/d3_psi0_bounds.json"
    output.write_text(json.dumps(result, allow_nan=False) + "\n")
    print(output)
