"""Turn a prediction into an advice card for the farmer, in English or Hindi.

The advice text lives in ``data/disease_info.json`` so that domain experts can
review and edit it without touching code. Treatment steps are shown only when
the model is reasonably sure; otherwise the card asks for a better photo.

    from advice import advice_card
    markdown = advice_card("wheat", "yellow_rust", confidence=0.91, lang="hi")
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ADVICE_FILE = PROJECT_ROOT / "data" / "disease_info.json"
LANGUAGES = ("en", "hi")
LOW_CONFIDENCE = 0.5

HEADINGS = {
    "en": {"signs": "Signs", "cause": "Cause", "now": "What to do now", "prevent": "Prevent it next season",
           "sources": "Sources", "unsure_title": "Not sure: please retake the photo",
           "unsure_body": ("The model is only {conf} sure, so no treatment is shown. Take a new photo of a single "
                           "leaf, close up, in daylight, filling most of the frame."),
           "maybe": "It might be:", "unreviewed": "Advice text not yet reviewed by an agriculture expert.",
           "near_level": ("The model is sure about the disease but not the exact level ({conf} for this level): "
                          "it may be one level higher or lower.")},
    "hi": {"signs": "लक्षण", "cause": "कारण", "now": "अभी क्या करें", "prevent": "अगले मौसम में बचाव",
           "sources": "स्रोत", "unsure_title": "पक्का नहीं: कृपया फ़ोटो दोबारा लें",
           "unsure_body": ("मॉडल केवल {conf} आश्वस्त है, इसलिए कोई उपचार नहीं दिखाया गया। एक ही पत्ती की पास से, "
                           "दिन की रोशनी में फ़ोटो लें, जिसमें पत्ती ज़्यादातर फ़्रेम भर दे।"),
           "maybe": "यह हो सकता है:", "unreviewed": "यह सलाह अभी किसी कृषि विशेषज्ञ ने जाँची नहीं है।",
           "near_level": ("मॉडल को रोग के बारे में भरोसा है, पर सही स्तर के बारे में नहीं (इस स्तर के लिए {conf}): "
                          "स्तर एक ऊपर या एक नीचे हो सकता है।")},
}


@lru_cache(maxsize=1)
def load_advice(path: Path = ADVICE_FILE) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def entry(crop: str, label: str) -> dict:
    """The advice for one class; chickpea severity levels share the wilt description."""
    crops = load_advice()["crops"]
    if crop not in crops or label not in crops[crop]:
        raise KeyError(f"No advice for {crop}/{label} in {ADVICE_FILE.name}")
    item = dict(crops[crop].get("_common", {}))
    item.update(crops[crop][label])
    return item


def _bullets(items: list[str]) -> str:
    return "\n".join(f"- {text}" for text in items)


def _footer(lang: str, source_ids: list[str]) -> str:
    data = load_advice()
    lines = [f"> {data['helpline'][lang]}", "", f"<sub>{data['disclaimer'][lang]}"]
    if not data.get("reviewed", False):
        lines[-1] += f" {HEADINGS[lang]['unreviewed']}"
    if source_ids:
        links = " · ".join(f"[{data['sources'][s]['title']}]({data['sources'][s]['url']})" for s in source_ids)
        lines[-1] += f"<br>{HEADINGS[lang]['sources']}: {links}"
    lines[-1] += "</sub>"
    return "\n".join(lines)


def advice_confidence(crop: str, label: str, top: list[tuple[str, float]]) -> float:
    """How sure the model is that this advice applies.

    For ordered severity levels (chickpea wilt) the advice for neighbouring levels is
    the same in practice, so probability one level up or down also counts.
    """
    probabilities = dict(top)
    levels = [key for key in load_advice()["crops"][crop] if key != "_common"]
    if "_common" not in load_advice()["crops"][crop] or label not in levels:
        return probabilities.get(label, 0.0)
    index = levels.index(label)
    return sum(p for other, p in probabilities.items() if other in levels and abs(levels.index(other) - index) <= 1)


def display_name(crop: str, label: str, lang: str = "en") -> str:
    item = entry(crop, label)
    name = item["name"][lang]
    if "level" in item:
        name += f" · {item['level'][lang].split(':')[0]}"
    return name


def advice_card(crop: str, label: str, confidence: float, lang: str = "en",
                alternatives: list[str] | None = None, top: list[tuple[str, float]] | None = None) -> str:
    """Markdown advice for the predicted class, or a 'retake the photo' card when unsure.

    Pass ``top`` (the model's (label, probability) list) so severity levels can pool
    neighbouring levels; otherwise ``confidence`` is used as is.
    """
    lang = lang if lang in LANGUAGES else "en"
    h = HEADINGS[lang]
    exact = confidence
    if top:
        confidence = advice_confidence(crop, label, top)
    if confidence < LOW_CONFIDENCE:
        options = [display_name(crop, alt, lang) for alt in (alternatives or [label])[:3]]
        body = [f"### {h['unsure_title']}", h["unsure_body"].format(conf=f"{confidence:.0%}"),
                f"{h['maybe']} {', '.join(options)}."]
        return "\n\n".join(body) + "\n\n" + _footer(lang, ["kcc"])

    item = entry(crop, label)
    parts = [f"### {item['name'][lang]}"]
    if "level" in item:
        parts.append(f"**{item['level'][lang]}**")
        if exact < LOW_CONFIDENCE:
            parts.append(f"_{h['near_level'].format(conf=f'{exact:.0%}')}_")
    parts.append(f"**{h['signs']}:** {item['symptoms'][lang]}")
    if item.get("cause", {}).get(lang):
        parts.append(f"**{h['cause']}:** {item['cause'][lang]}")
    parts.append(f"**{h['now']}**\n\n{_bullets(item['act_now'][lang])}")
    if item.get("prevent", {}).get(lang):
        parts.append(f"**{h['prevent']}**\n\n{_bullets(item['prevent'][lang])}")
    return "\n\n".join(parts) + "\n\n" + _footer(lang, item.get("sources", []))


if __name__ == "__main__":
    import sys
    crop, label = sys.argv[1], sys.argv[2]
    print(advice_card(crop, label, confidence=float(sys.argv[3]) if len(sys.argv) > 3 else 0.9,
                      lang=sys.argv[4] if len(sys.argv) > 4 else "en"))
