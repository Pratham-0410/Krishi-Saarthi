"""Checks that every class the models can predict has complete advice in both languages.

Run:  python3 tests/test_disease_info.py      (or: python3 -m pytest tests)
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "inference"))

from advice import LANGUAGES, advice_card, advice_confidence, entry, load_advice  # noqa: E402

# The classes each crop's models predict (same order as the training manifest).
LABELS = {
    "wheat": ["aphid", "black_rust", "blast", "brown_rust", "common_root_rot", "fusarium_head_blight", "healthy",
              "leaf_blight", "mildew", "mite", "septoria", "smut", "stem_fly", "tan_spot", "yellow_rust"],
    "chickpea": ["severity_1_highly_resistant", "severity_3_resistant", "severity_5_moderately_resistant",
                 "severity_7_susceptible", "severity_9_highly_susceptible"],
    "soybean": ["diseased", "healthy"],
}


def test_labels_match_trained_models():
    results = ROOT / "results"
    for crop, labels in LABELS.items():
        for metrics in (results / crop).glob("*/metrics.json"):
            assert json.loads(metrics.read_text())["labels"] == labels, metrics


def test_every_label_has_complete_advice():
    for crop, labels in LABELS.items():
        for label in labels:
            item = entry(crop, label)
            for field in ("name", "symptoms", "act_now"):
                for lang in LANGUAGES:
                    assert item[field][lang], f"{crop}/{label} missing {field}.{lang}"
            for lang in LANGUAGES:
                assert len(item["act_now"][lang]) == len(item["act_now"]["en"]), f"{crop}/{label} act_now {lang}"
                assert len(item.get("prevent", {}).get(lang, [])) == len(item.get("prevent", {}).get("en", []))


def test_sources_exist():
    data = load_advice()
    for crop, labels in LABELS.items():
        for label in labels:
            for source in entry(crop, label).get("sources", []):
                assert source in data["sources"], f"{crop}/{label} cites unknown source {source}"


def test_cards_render():
    for crop, labels in LABELS.items():
        for label in labels:
            for lang in LANGUAGES:
                card = advice_card(crop, label, 0.9, lang)
                assert card.startswith("### ") and "1800-180-1551" in card
                unsure = advice_card(crop, label, 0.3, lang, alternatives=labels[:2])
                assert "1800-180-1551" in unsure and "propiconazole" not in unsure.lower()


def test_severity_pools_neighbouring_levels():
    levels = LABELS["chickpea"]
    top = [(levels[3], 0.36), (levels[4], 0.34), (levels[2], 0.26), (levels[0], 0.02), (levels[1], 0.02)]
    assert abs(advice_confidence("chickpea", levels[3], top) - 0.96) < 1e-9  # levels 5, 7 and 9
    assert abs(advice_confidence("chickpea", levels[0], top) - 0.04) < 1e-9  # levels 1 and 3 only
    card = advice_card("chickpea", levels[3], 0.36, "en", top=top)
    assert "What to do now" in card and "one level higher or lower" in card
    wheat_top = [("yellow_rust", 0.4), ("brown_rust", 0.35), ("black_rust", 0.25)]
    assert advice_confidence("wheat", "yellow_rust", wheat_top) == 0.4  # no pooling for named diseases
    assert "What to do now" not in advice_card("wheat", "yellow_rust", 0.4, "en", top=wheat_top)


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok ", name)
