import json

from main import main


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
