import json

from main import main


def test_cli_reports_invalid_config_cleanly(tmp_path, capsys):
    args = ["--earths", "5", "--min-parents", "6", "--max-parents", "5", "--no-plots"]
    assert main([*args, "--output-dir", str(tmp_path)]) == 2
    assert "error:" in capsys.readouterr().err


def test_cli_rejects_nan_beneficial_share(tmp_path, capsys):
    code = main(["--generations", "1", "--beneficial-share", "nan", "--no-plots", "--output-dir", str(tmp_path)])
    assert code == 2
    assert "finite" in capsys.readouterr().err


def test_cli_end_to_end(tmp_path, capsys):
    assert main(["--generations", "15", "--seed", "42", "--output-dir", str(tmp_path)]) == 0
    data = json.loads((tmp_path / "multiverse_seed42.json").read_text(encoding="utf-8"))
    assert data["data_type"] == "simulated"
    assert len(data["original_earths"]) == 100
    chars = data["final_earth"]["characteristics"]
    assert len(chars) == 16 and all(1 <= c["source_earth"] <= 100 for c in chars)
    assert len(data["final_earth"]["source_universes"]) >= 3
    charts = [
        "fitness_over_generations",
        "original_earths",
        "final_earth_radar",
        "average_best_optimized",
        "source_universes",
    ]
    for name in charts:
        assert (tmp_path / f"{name}.png").stat().st_size > 1000
    out = capsys.readouterr().out
    assert "SIMULATED DATA" in out and "Source" in out and "Generations required" in out
