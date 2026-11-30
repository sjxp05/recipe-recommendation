"""Slot aliases and mention matching used in the recipe masking experiments."""

import re
from collections import defaultdict

ROLES = {
    "요리 중심재료": "Main ingredient",
    "구성·풍미": "Body and flavor",
    "간·향 조절": "Seasoning and aroma",
    "조리 매개·지방": "Cooking medium or fat",
    "수분·조리액": "Moisture or cooking liquid",
    "결합·혼합": "Binding or blending",
    "팽창": "Leavening",
    "농도 형성": "Thickening",
    "장식·마무리": "Garnish or finishing",
    "미확정": "Undetermined",
}

WORD = re.compile(r"[^\W_]+", re.UNICODE)
MARK = re.compile(r"\[MASK:(I\d+|AMBIG)(?:\|[^\]]+)?\]")
# Common adjectives, quantities, forms and cooking verbs alone do not identify a listed ingredient.
MODIFIERS = set(
    """a an and the or of in on with for to from as at by un unsalted salted hot cold
sweet sour plain prepared fresh dried frozen chopped ground minced diced sliced grated crushed shredded
roasted toasted cooked uncooked raw canned packed drained peeled pitted seeded whole half large medium small
thin thick light dark white brown red green black yellow blue orange pink golden clear lean fat free low
reduced sodium no non stick extra virgin unsweetened sweetened flavored flavour flavor natural instant
quick cooking cook seasoning season mix mixed mixture spread spreadable softened soft hard melted melting
boiling boiled boil dry wet powder powdered paste liquid solid pieces piece strips cut cubes cubed fine
finely coarsely cup cups ounce ounces pound pounds tablespoon tablespoons teaspoon teaspoons tsp tbsp
can package packet box clove cloves bunch pinch splash dash taste optional desired divided inch room
temperature used use without style regular purpose food grade any more less preferably best""".split()  # noqa: SIM905
)


def canonical(word):
    word = word.casefold()
    irregular = {
        "leaves": "leaf",
        "knives": "knife",
        "halves": "half",
        "loaves": "loaf",
        "tomatoes": "tomato",
        "potatoes": "potato",
        "chiles": "chile",
        "chillies": "chilli",
        "chilies": "chili",
    }
    if word in irregular:
        return irregular[word]
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if word.endswith(("shes", "ches", "xes")):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def words(text):
    return tuple(canonical(m.group()) for m in WORD.finditer(text))


def title_aliases(title, tagged):
    # Recover explicit title mentions from the upstream masker by anchoring its unchanged text.
    tags = list(MARK.finditer(tagged))
    if not tags:
        return []
    pattern = ""
    end = 0
    for m in tags:
        pattern += re.escape(tagged[end : m.start()]) + "(.+?)"
        end = m.end()
    found = re.fullmatch(pattern + re.escape(tagged[end:]), title, re.IGNORECASE)
    if not found:
        return []
    return [
        (words(surface), tag[1])
        for tag, surface in zip(tags, found.groups(), strict=True)
        if tag[1] != "AMBIG" and len(words(surface)) <= 8
    ]


def aliases(names, normalized):
    phrases = defaultdict(dict)
    for i, name in enumerate(names):
        slot = f"I{i}"
        for term in {name, normalized.get(name.strip().lower(), name)}:
            toks = words(term)
            if not toks:
                continue
            phrases[toks][slot] = 3
            for start in range(len(toks)):
                for stop in range(start + 1, len(toks) + 1):
                    part = toks[start:stop]
                    if any(
                        w.isalpha() and len(w) > 1 and w not in MODIFIERS for w in part
                    ):
                        phrases[part][slot] = max(1, phrases[part].get(slot, 0))
    return phrases


def replace_mentions(text, phrases, hints, title_matches=()):
    local = dict(phrases)
    for tokens, slot in title_matches:
        if tokens:
            local[tokens] = {slot: 4}
    matches = list(WORD.finditer(text))
    sequence = [canonical(m.group()) for m in matches]
    max_len = max(map(len, local), default=0)
    out = []
    i = end = 0
    while i < len(matches):
        for j in range(min(len(matches), i + max_len), i, -1):
            key = tuple(sequence[i:j])
            candidates = local.get(key, {})
            # A full listed name always qualifies; partial aliases need same-step evidence.
            # Do not span clause boundaries just because neighboring words match a name.
            if not candidates or re.search(
                r"[,;.!?]", text[matches[i].end() : matches[j - 1].start()]
            ):
                continue
            allowed = {s: r for s, r in candidates.items() if r >= 3 or s in hints}
            if key == ("water",):
                allowed = {s: r for s, r in allowed.items() if r >= 3}
            if not allowed:
                continue
            rank = max(allowed.values())
            strongest = {s for s, r in allowed.items() if r == rank}
            choices = strongest & hints or strongest
            replacement = "/".join(sorted(choices, key=lambda s: int(s[1:])))
            # Adjacent words aligned to a single compound ingredient form a single reference.
            if (
                out
                and out[-1] == replacement
                and not text[end : matches[i].start()].strip()
            ):
                pass
            else:
                out.extend((text[end : matches[i].start()], replacement))
            end = matches[j - 1].end()
            i = j
            break
        else:
            i += 1
    return "".join(out) + text[end:]
