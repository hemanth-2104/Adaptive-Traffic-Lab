import pytest
from fastapi.testclient import TestClient

from nslcot.api import app
from nslcot.io import ROOT, load_json


@pytest.mark.parametrize(("model", "family"), [
    ("ensemble_gru_1", "GRU1"),
    ("ensemble_gru_5", "GRU5"),
    ("ensemble_gru_1_5", "GRU1+GRU5"),
])
def test_dec_ensemble_matches_evaluation(model, family):
    pilot = load_json(ROOT / "tests/dec_update_pilot_expected.json")
    expected = pilot["predictions"][family]
    with TestClient(app) as client:
        for index, record in enumerate(pilot["ids"]):
            for auto, mode in [(False, "advisory"), (True, "pilot/automatic")]:
                response = client.post("/api/predict", json={
                    "record_id": record, "model": model, "automatic_correction": auto,
                })
                response.raise_for_status()
                result = response.json()
                assert result["seeds"] == [18, 42, 572]
                assert result["probabilities"]["yes"] == pytest.approx(expected["p_yes"][index], abs=1e-5)
                assert result["verification"]["final"] == expected[mode][index]


def test_dec_update_summary_available_with_release_assets():
    with TestClient(app) as client:
        response = client.get("/api/dec-update")
        response.raise_for_status()
        result = response.json()
        assert result["decision"]["primary"] == "GRU3"
        assert result["decision"]["checker"] == "advisory"
        assert result["fresh"]["questions"] == 150
        assert result["fresh"]["scenes"] == 50
        for name in ("GRU3", "GRU1", "GRU5", "GRU1+GRU5", "GRU1+GRU3",
                     "GRU1+GRU3+GRU5", "Feedforward", result["validation"]["best_linear"]):
            assert "advisory" in result["validation"]["validation"][name]
            assert "pilot/automatic" in result["pilot"]["metrics"][name]
            assert "advisory" in result["diagnostic"]["metrics"][name]
            assert "pilot/automatic" in result["fresh"]["metrics"][name]
