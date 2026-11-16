"""Regenerates ref2va-samples.json: the English requests of the C# composer and what the Python original
(studio-sequences/src/sequences/redaction/ref2va.py) answers for the same content.

    python gen_ref2va_samples.py <path to the studio-sequences clone>

Only needed when a sample changes; the C# parity test reads the JSON.
"""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(sys.argv[1]) / "src"))
from sequences.domaine.erreurs import ErreurMetier  # noqa: E402
from sequences.redaction import ref2va as py  # noqa: E402

ERROR_CODES = {"champ_requis": "field_required", "structure_multiple": "multiple_structures", "reference_structure_non_video": "structure_not_video", "personnage_en_double": "duplicate_character"}

STRUCTURE = {
    "path": "/data/previz.mp4", "video": True, "role": "structure",
    "description": "everything beyond the windshield is deliberately out of focus.",
    "provides": "the static camera and its framing,  the slow glide of the car",
    "keeps": "the static camera, the framing of the whole windshield and the slow glide of the car",
}
CHARACTER = {
    "name": "Pixi", "description": "a small living cartoon spirit character, glossy and white",
    "anatomy": "a large smooth round head with very large eyes", "action": "Pixi hops onto the dashboard; then it waits;",
    "gestures": "exactly like a small cat", "placement": "is small, in the lower center of the frame",
    "support": "the dashboard", "constants": ["has no tail", "never speaks."],
}
SAMPLES = {
    "minimal": {"framing": "A static medium shot of a street", "style": "photorealistic night footage.", "summary": "a quiet street at night"},
    "structure_character_element": {
        "framing": "Static camera on the windshield, the street beyond is blurred;", "style": "photorealistic live-action night footage",
        "summary": "Pixi waits on the dashboard", "references": [STRUCTURE], "characters": [CHARACTER],
        "elements": [{"description": "a rainy neon street with irregular shop fronts, wet asphalt and a few passers-by", "retained": "only the placement of the windshield frame is retained", "invented": "its buildings, signs and details"}],
        "details": ["The rain streaks the glass", "  ", "Headlights sweep slowly!"], "sound": "Soft rain and an engine hum", "music": "A low synth pad,",
        "constraints": ["no fog", "no lens flare."], "fixedCamera": True, "continuation": False,
    },
    "continuation_two_characters": {
        "framing": "The camera stays still", "style": "a hand-painted cartoon", "summary": "the duo keeps walking", "continuation": True, "fixedCamera": False,
        "characters": [CHARACTER, {"name": "Bobo", "description": "a tall grey robot", "anatomy": "a boxy torso on thin legs", "action": "Bobo follows Pixi", "constants": []}],
        "references": [{"path": "/data/look.png", "video": False, "role": "style", "description": "a moody neon still", "keeps": "only its colour palette is retained"}, {"path": "/data/set.png", "video": False, "role": "decor", "description": "a car interior", "preservation": "fully_preserved"}],
        "elements": [{"description": "a rigid car cabin", "retained": "only the seats are retained", "organic": False}, {"description": "a tree line", "retained": "only its silhouette is retained"}],
    },
    "error_missing_field": {"framing": "", "style": "x", "summary": "y"},
    "error_two_structures": {"framing": "a", "style": "b", "summary": "c", "references": [STRUCTURE, STRUCTURE]},
    "error_structure_image": {"framing": "a", "style": "b", "summary": "c", "references": [{**STRUCTURE, "video": False}]},
    "error_duplicate_character": {"framing": "a", "style": "b", "summary": "c", "characters": [CHARACTER, {**CHARACTER, "name": " pixi "}]},
}


def to_py(r):
    refs = tuple(py.Reference(chemin=x["path"], video=x["video"], role=x["role"], description=x.get("description", ""), apporte=x.get("provides", ""), conserve=x.get("keeps", ""), conservation=x.get("preservation")) for x in r.get("references", []))
    chars = tuple(py.Personnage(nom=c["name"], description=c["description"], anatomie=c["anatomy"], action=c["action"], gestes=c.get("gestures", py.GESTES_PAR_DEFAUT), placement=c.get("placement", ""), support=c.get("support", ""), constantes=tuple(c.get("constants", []))) for c in r.get("characters", []))
    els = tuple(py.Element(description=e["description"], retenu=e["retained"], invente=e.get("invented", ""), organique=e.get("organic", True)) for e in r.get("elements", []))
    return py.Demande(cadrage=r["framing"], style=r["style"], resume=r["summary"], personnages=chars, references=refs, elements=els, details=tuple(r.get("details", [])), son=r.get("sound", ""), musique=r.get("music", ""), contraintes=tuple(r.get("constraints", [])), camera_fixe=r.get("fixedCamera", True), continuation=r.get("continuation", False))


out = []
for name, request in SAMPLES.items():
    try:
        result = py.rediger(to_py(request))
        out.append({"name": name, "request": request, "prompt": result.prompt, "labels": {"references": result.etiquettes["references"], "characters": result.etiquettes["personnages"], "elements": result.etiquettes["elements"]}})
    except ErreurMetier as e:
        out.append({"name": name, "request": request, "error": ERROR_CODES[e.code]})
pathlib.Path(__file__).with_name("ref2va-samples.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(f"{len(out)} samples")
