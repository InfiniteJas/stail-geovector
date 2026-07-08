"""Repairs DXF files produced by LibreDWG.

LibreDWG (dwg2dxf) may emit raw line breaks inside text values (MTEXT and
similar), which breaks the strict group-code/value line alternation of the
DXF format and makes the file unreadable for ezdxf. This module re-joins
such continuation lines into the preceding value using the DXF escape
sequence ``\\P``.

Typical usage:

    python -m geovector.dxf_repair input_raw.dxf output_fixed.dxf
"""

from __future__ import annotations

import argparse
import logging

logger = logging.getLogger(__name__)


def repair_dxf(src_path: str, dst_path: str, encoding: str = "utf-8") -> int:
    """Repairs a DXF file with raw newlines inside text values.

    The DXF format alternates group-code lines and value lines. When a value
    line was split by a raw newline, the follow-up fragment is not a valid
    integer group code; such fragments are appended back to the previous
    value, separated by the DXF newline escape ``\\P``.

    Args:
        src_path: Path to the broken DXF file (output of dwg2dxf).
        dst_path: Path where the repaired DXF file is written.
        encoding: Text encoding used to read and write the files.

    Returns:
        Number of continuation lines that were re-joined.
    """
    with open(src_path, "r", encoding=encoding, errors="replace") as f:
        lines = f.read().splitlines()
    while lines and not lines[-1].strip():
        lines.pop()

    out: list[str] = []
    joined = 0
    expect_code = True
    for line in lines:
        if expect_code:
            token = line.strip()
            if token.lstrip("-").isdigit():
                out.append(line)
                expect_code = False
            else:
                # Raw newline inside the previous value line.
                if out:
                    out[-1] = out[-1] + "\\P" + line
                    joined += 1
        else:
            out.append(line)
            expect_code = True

    with open(dst_path, "w", encoding=encoding) as f:
        f.write("\n".join(out) + "\n")
    logger.info("Repaired %s -> %s, re-joined %d lines", src_path, dst_path, joined)
    return joined


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", help="Input DXF file produced by dwg2dxf.")
    parser.add_argument("dst", help="Output path for the repaired DXF file.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    repair_dxf(args.src, args.dst)


if __name__ == "__main__":
    main()
