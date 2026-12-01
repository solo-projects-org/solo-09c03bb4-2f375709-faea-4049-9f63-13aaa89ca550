"""Build demo Arrow IPC streams for the smoke test.

    python scripts/make_demo_stream.py demo.arrow
    python scripts/make_demo_stream.py demo.arrow demo_v2.arrow

The first stream has three record batches whose dictionaries deliberately
disagree: index 0 is 气孔 in batch 0, 缩松 in batch 1 and 气孔 again in batch 2
— the exact situation the service must not get wrong.

The optional second stream is a 换报 of the same lot: index 0 again means a
different defect in each segment (冷隔 / 缩松 / 气孔), which demonstrates that
diagnostics for the superseded version stay queryable after the replacement.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.ipc as ipc


def batch(parts, lines, dictionary, indices):
    return pa.record_batch(
        [
            pa.array(parts, type=pa.string()),
            pa.array(lines, type=pa.string()),
            pa.DictionaryArray.from_arrays(
                pa.array(indices, type=pa.int32()),
                pa.array(dictionary, type=pa.string()),
            ),
        ],
        names=["part_no", "line_no", "defect_name"],
    )


def demo_v1():
    return [
        batch(
            ["P-1001", "P-1002", "P-1003"],
            ["L1", "L1", "L2"],
            ["气孔", "砂眼"],
            [0, 1, 0],
        ),
        batch(
            ["P-1004", "P-1005"],
            ["L2", "L3"],
            ["缩松"],
            [0, 0],
        ),
        batch(
            ["P-1006", "P-1007"],
            ["L3", "L3"],
            ["气孔", "夹渣"],
            [1, 0],
        ),
    ]


def demo_v2():
    return [
        batch(
            ["P-2001", "P-2002"],
            ["L1", "L1"],
            ["冷隔", "气孔"],
            [0, 1],
        ),
        batch(
            ["P-2003", "P-2004"],
            ["L2", "L2"],
            ["缩松", "冷隔"],
            [1, 0],
        ),
        batch(
            ["P-2005", "P-2006", "P-2007"],
            ["L3", "L3", "L3"],
            ["气孔", "缩松", "夹渣"],
            [0, 1, 2],
        ),
    ]


def write(out: Path, batches) -> None:
    sink = pa.BufferOutputStream()
    with ipc.new_stream(sink, batches[0].schema) as writer:
        for b in batches:
            writer.write_batch(b)
    out.write_bytes(sink.getvalue().to_pybytes())
    print(f"wrote {out} ({out.stat().st_size} bytes, {sum(b.num_rows for b in batches)} rows)")


def main() -> int:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "demo.arrow")
    write(out, demo_v1())
    if len(sys.argv) > 2:
        write(Path(sys.argv[2]), demo_v2())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
