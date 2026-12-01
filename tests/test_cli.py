"""End-to-end CLI tests for `bh`."""

from pathlib import Path

from blackhole.cli import main


def test_cli_compress_inspect_decompress(tmp_path: Path, capsys) -> None:
    src = tmp_path / "sample.csv"
    src.write_text(
        "ts,val,flag\n" + "".join(f"{1000 + i},{i % 5},OK\n" for i in range(150)),
        encoding="utf-8",
    )
    arc = tmp_path / "sample.csv.bh"
    out = tmp_path / "restored.csv"

    assert main(["compress", str(src), "-o", str(arc), "--mode", "singularity"]) == 0
    assert arc.exists()
    assert main(["inspect", str(arc)]) == 0
    assert main(["decompress", str(arc), "-o", str(out)]) == 0
    assert out.read_bytes() == src.read_bytes()

    captured = capsys.readouterr()
    assert "Verified:" in captured.out
