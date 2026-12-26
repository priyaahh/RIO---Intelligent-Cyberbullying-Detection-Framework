"""
agents/preprocessing.py

PreprocessingAgent:
- Cleans and normalizes text inputs using the project's established preprocessing logic.
- Preserves casing, language, and punctuation as required by transformer tokenizers.
- Sets `cleaned_text` on the AgentMessage.
"""

import re
import sys
from pathlib import Path
from .schemas import AgentMessage

# Reference project root for imports
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Common internet slang, acronyms, and leetspeak obfuscations mapped to canonical phrases
# so both feature-based models and fallback heuristics recognize them reliably.
_SLANG_EXPANSIONS = [
    (re.compile(r"\bstfu+\b"), "shut the fuck up"),
    (re.compile(r"\bgtfo+\b"), "get the fuck out"),
    (re.compile(r"\bkys\b"), "kill yourself"),
    (re.compile(r"\bkms\b"), "kill myself"),
    (re.compile(r"\bsmd\b"), "suck my dick"),
    (re.compile(r"\bpos\b"), "piece of shit"),
    (re.compile(r"\bsob\b"), "son of a bitch"),
    (re.compile(r"\bmf\b"), "motherfucker"),
    (re.compile(r"\bmfs\b"), "motherfuckers"),
    (re.compile(r"\baf\b"), "as fuck"),
    (re.compile(r"\bwt+f+\b"), "what the fuck"),
    (re.compile(r"\bffs\b"), "for fucks sake"),
    (re.compile(r"\bomfg\b"), "oh my fucking god"),
    (re.compile(r"\bf\s*u\b"), "fuck you"),
    (re.compile(r"\bf(?:[u\*@]c?k+|ck+)(?:in|ing)?\b"), "fuck"),
    (re.compile(r"\bb[i!1\*x]tc?h+(?:es)?\b"), "bitch"),
    (re.compile(r"\bsh[i!1\*x]t+\b"), "shit"),
    (re.compile(r"\b[@a][s\$]{2,}(?:hole)?\b"), "asshole"),
    (re.compile(r"\bf[@a]g+(?:s|ot|ots|got|gots)?\b"), "faggot"),
    (re.compile(r"\bn[i!1]gg(?:a|er|ers|as)\b"), "nigger"),
    (re.compile(r"\bk[i!1]ll\b"), "kill"),
    (re.compile(r"\bret[@a]rd(?:ed)?\b"), "retard"),
    (re.compile(r"\bwh[o0]re\b"), "whore"),
    (re.compile(r"\bsl[u\*]t\b"), "slut"),
    (re.compile(r"\bthot\b"), "hoe"),
]


def enrich_slang_for_features(text: str) -> str:
    """
    Returns original text plus expanded slang/obfuscation tokens for lexical/char models.
    Preserves original text so context and exact tokens are never lost.
    """
    if text is None:
        return ""
    raw = str(text).strip()
    if not raw:
        return ""

    low = raw.lower()
    # Collapse 3+ repeated letters (e.g. 'stfuuuu' -> 'stfuu', 'biitch' -> 'biitch')
    collapsed = re.sub(r"(.)\1{2,}", r"\1\1", low)
    # Also test single-collapsed version for elongated acronyms like 'stfuuuu' -> 'stfu'
    single_collapsed = re.sub(r"(.)\1+", r"\1", low)

    extras = []
    for variant in (low, collapsed, single_collapsed):
        for pat, expansion in _SLANG_EXPANSIONS:
            if pat.search(variant) and expansion not in extras:
                extras.append(expansion)

    if single_collapsed != low and single_collapsed not in extras:
        extras.append(single_collapsed)

    if extras:
        return f"{raw} {' '.join(extras)}"
    return raw


class PreprocessingAgent:
    """
    Cleans text matching the preprocessing behavior of the training pipeline.
    """

    def __init__(self, name: str = "PreprocessingAgent"):
        self.name = name

    def clean_text(self, text: str) -> str:
        """
        Applies standard text cleaning matching the training data preparation:
        - Ensures valid string type
        - Strips surrounding whitespace
        - Preserves punctuation, casing, and emojis needed for cyberbullying signals
        """
        if text is None:
            return ""
        cleaned = str(text).strip()
        return cleaned

    def run(self, message: AgentMessage) -> AgentMessage:
        """Executes text cleaning on a single AgentMessage."""
        if message.status == "ERROR":
            return message

        cleaned = self.clean_text(message.text)
        if not cleaned:
            message.status = "ERROR"
            message.error = "Text was empty after preprocessing."
            return message

        message.cleaned_text = cleaned
        message.status = "PREPROCESSED"
        return message

