"""Turn a short instruction into a brick colour and a bin name.

"pick the pink brick and put it in the green bin" -> ("pink", "green").
Keyword matching, no language model: the set of colours and bins is small
and known.
"""

import re

from shalemaro.classical.detect import HUE_NAMES

COLORS = tuple(dict.fromkeys(name for _, name in HUE_NAMES))
SYNONYMS = {
    "light blue": "blue",
    "cyan": "blue",
    "magenta": "pink",
    "violet": "purple",
    "light green": "lime",
}
BIN_WORDS = ("bin", "bowl", "plate", "box")


def parse_instruction(
    text: str, bins: list[str]
) -> tuple[str | None, str | None]:
    """Brick colour and bin named in ``text``; ``None`` where not named.

    The bin is the known bin name closest before a bin word ("green bin"),
    else any known bin name after "in"/"into"/"to". The colour is the
    first colour word that is not part of the bin phrase.
    """
    words = text.lower()
    for phrase, canon in SYNONYMS.items():
        words = words.replace(phrase, canon)
    tokens = re.findall(r"[a-z0-9_]+", words)

    bin_name, bin_at = None, None
    for i, tok in enumerate(tokens):
        if tok in bins and (
            (i + 1 < len(tokens) and tokens[i + 1] in BIN_WORDS)
            or any(t in ("in", "into", "to") for t in tokens[:i])
        ):
            bin_name, bin_at = tok, i
    color = next(
        (tok for i, tok in enumerate(tokens) if tok in COLORS and i != bin_at),
        None,
    )
    return color, bin_name
