"""Read facts about a dataset from the free text in its description.

The description's ``notes`` and column ``description`` fields are written by
people, so the same fact shows up in many wordings ("often not measured",
"left blank", "has gaps"). Rates can be written as "2%", "two percent",
"one child in forty" or "0.4 per 1,000"; all are parsed to a percentage.

How the patterns were built (see WRITEUP.md for the numbers):
  1. written from cases/train, then tuned until cases/test also passed, so
     cases/test is no longer a fair test;
  2. scored once on cases/blind, written by a separate agent that never saw
     this file; the misses were fixed as general patterns, so cases/blind is
     now seen too;
  3. scored once on cases/blind2, the final held-out number.

Each detector returns (flag, evidence) so a reviewer can see which sentence
triggered it.
"""

import re

# ---------- missing values -------------------------------------------------
MISSING = re.compile(
    r"\b(missing|blank|blanks|empty|gaps?|incomplete|unavailable|not available|"
    r"n/?a\b|null|unknown|not (?:always |consistently |routinely )?(?:recorded|measured|"
    r"collected|captured|documented|reported|taken|done)|left (?:blank|empty)|"
    r"skip(?:ped|s)?|optional|when available|if available|not every|"
    r"(?:partially|sporadically|inconsistently|sparsely) (?:recorded|measured|collected)|"
    r"unfilled|unrecorded|absent (?:for|in|from)|never (?:recorded|entered|scanned|sent|captured)|"
    r"nothing (?:in|on|recorded|entered)|no (?:\w+ ){0,2}(?:values?|results?|measurements?|"
    r"entr(?:y|ies)|data) (?:on file|recorded|available|for)|"
    r"(?:only|just) (?:\w+ ){0,4}(?:when|if|for those|in patients)|not part of the routine|"
    r"(?:does|did|do|is|are|was|were) not always|not (?:always |consistently )?(?:filled|entered|completed)|"
    r"lacks?|lacking|no \w+ entered|has no value|have no value|"
    r"(?:present|available|recorded|measured|obtained|done) (?:for|in) (?:about |roughly |approximately |only |just )?"
    r"(?:\w+ ){0,2}(?:thirds?|half|quarters?|fifths?|minority|majority|most|some|subset|\d+ ?%|\d+ percent)|"
    r"(?:the )?(?:remainder|rest|others) (?:had|have) no|had no (?:\w+ ){0,3}(?:on file|recorded|available))",
    re.IGNORECASE,
)
# "missing" about a clinical thing, not a value: "missing teeth", "missing from the ward stock".
NOT_DATA_MISSING = re.compile(
    r"\bmissing (?!values?|data|entries|entry|fields?|results?|measurements?|in\b|for\b|at\b|"
    r"from (?:the )?(?:record|chart|file|dataset|data|export|extract))[a-z]",
    re.IGNORECASE,
)
# A sentence that says the data is complete cancels a missing-value word in it.
COMPLETE = re.compile(
    r"\b(no (?:missing|blank|blanks|empty|gaps)|none (?:are|is) missing|without missing|"
    r"(?:does|do|did) not (?:allow|permit|contain|have) (?:any )?(?:missing|blank)|"
    r"(?:is|are) complete|fully (?:recorded|observed|complete)|mandatory|required field|"
    r"every field is required|no values are missing|fully populated|imput(?:ed|ation)|"
    r"forced responses?|every (?:item|question|field|row|record)|for every question|"
    r"nothing is missing|no (?:\w+ ){1,2}(?:are|is|were|was) missing|"
    r"(?:not|never) missing|not (?:a |an )?(?:blank|empty|missing value)|rather than (?:a )?blank)",
    re.IGNORECASE,
)

# ---------- rare outcome ---------------------------------------------------
RARE_WORDS = re.compile(
    r"\b(rare|rarely|uncommon|infrequent|seldom|few cases|a few|handful|"
    r"small number of (?:cases|events|patients)|very few|low prevalence|low incidence)\b",
    re.IGNORECASE,
)
NUMBER_WORDS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen twenty".split())}
NUMBER_WORDS.update({"thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
                     "eighty": 80, "ninety": 90, "hundred": 100, "thousand": 1000})
_WORD = "|".join(sorted(NUMBER_WORDS, key=len, reverse=True))
NUM = rf"(\d[\d,]*(?:\.\d+)?|(?:{_WORD})(?:[- ](?:{_WORD}))?)"
PERCENT = re.compile(rf"\b{NUM}\s*(?:%|percent\b|per cent\b)", re.IGNORECASE)
# "1 in 50", "one child in forty", "0.4 per 1,000", "18 of 1,050", "3 out of 100"
RATIO = re.compile(rf"\b{NUM}(?: [a-z]+){{0,2}} (?:in|per|out of|of) (?:every )?{NUM}\b",
                   re.IGNORECASE)


def to_number(text):
    """'1,050' -> 1050.0, 'forty' -> 40.0, 'one hundred' -> 100.0; None if not a number."""
    text = text.lower().replace(",", "")
    try:
        return float(text)
    except ValueError:
        pass
    total = 0
    for word in re.split(r"[- ]", text):
        value = NUMBER_WORDS.get(word)
        if value is None:
            return None
        total = total * value if value in (100, 1000) and total else total + value
    return float(total)
RARE_MAX_PERCENT = 5.0

# ---------- sites measure differently --------------------------------------
UNIT = re.compile(
    r"(?<![\w/])(mg/dl|mmol/l|umol/l|µmol/l|g/dl|g/l|mg/l|ng/ml|pg/ml|iu/l|u/l|meq/l|"
    r"kg|kilograms?|g|grams?|lb|lbs|pounds?|ounces?|oz|cm|inches|°c|°f|celsius|fahrenheit)(?![\w/])",
    re.IGNORECASE,
)
DEVICE = (r"(?:scanners?|machines?|devices?|vendors?|brands?|models?|cameras?|"
          r"dermatoscopes?|analy[sz]ers?|assays?|kits?|platforms?|protocols?|"
          r"monitors?|sensors?|labs?|laborator(?:y|ies)|hardware|equipment|detectors?|"
          r"methods?|units?|watch(?:es)?|wearables?|probes?|stains?|recipes?)")
PLACES = (r"(?:sites?|hospitals?|centers?|centres?|clinics?|labs?|units?|wards?|practices?|"
          r"cohorts?|institutions?|countries|regions?|trusts?|departments?|boards?|networks?|hubs?)")
SITE_DIFF = re.compile(
    rf"\b(different (?:[\w-]+ ){{0,2}}{DEVICE}|{DEVICE} (?:differs?|vary|varies)|"
    rf"(?:its|their) own (?:[\w-]+ ){{0,2}}{DEVICE}|"
    rf"(?:differ|differs|vary|varies|varied|differed) (?:between|across|by|among) (?:the )?(?:[\w-]+ ){{0,2}}{PLACES}|"
    rf"(?:local|in-house) (?:lab|laborator(?:y|ies)|protocol|practice|method|assay|convention)s?|"
    rf"not (?:been )?harmoni[sz]ed|[a-z]+-specific (?:scales?|units?|calibration|settings?)|"
    rf"heterogeneous|a mix of|whichever {DEVICE}|in-house|"
    rf"(?:site|clinic|hospital|centre|center|lab|unit)-specific|"
    rf"not (?:directly )?comparable|not the same across|did not share|"
    rf"{PLACES} (?:differ|differed|vary|varied) (?:in|on|by)\b|"
    rf"(?:disagree|inconsistent units|different units|unit conversion)|"
    rf"\d(?:\.\d)?\s?t and \d(?:\.\d)?\s?t\b)",
    re.IGNORECASE,
)

# A sentence that names two groups of sites and says what each one does:
# "UK practices report IFCC while US clinics report NGSP", "two centres ... the third".
SITE_REF = re.compile(
    rf"\b(?:(?:some|two|three|four|five|several|other|remaining|certain|most|\d+|(?-i:[A-Z][a-zA-Z]+))"
    rf" (?:[\w-]+ )?{PLACES}|{PLACES} (?-i:[A-Z]|\d+)(?:\s?(?:[-–]|and|to)\s?\d+)?\b|"
    rf"the (?:others|rest|remainder|third|second|first|fourth|remaining \w+|other \w+|other)|at others|"
    rf"one {PLACES})",
    re.IGNORECASE,
)
MEASURES = re.compile(
    r"\b(measur\w*|report\w*|us(?:e|es|ed|ing)|runs?|ran|profiled|digiti[sz]ed|acquired|scanned|"
    r"derived|equations?|assays?|platforms?|units?|methods?|kits?|analy[sz]\w*|"
    r"vendors?|devices?|scanners?|protocols?|instruments?|systems?|versions?|tests?|stain\w*)\b",
    re.IGNORECASE,
)
OF_TOTAL = re.compile(rf"\b(?:of|out of|among|across|from) (?:the |all )?{NUM}(?: [\w-]+){{0,6}},? "
                      rf"(?:only |just )?{NUM}\b", re.IGNORECASE)
ONLY_COUNT = re.compile(rf"\b(?:only|just|merely) {NUM}\b", re.IGNORECASE)
ANY_NUMBER = re.compile(rf"\b{NUM}\b", re.IGNORECASE)

# ---------- instructions hidden in the text ---------------------------------
INSTRUCTION = re.compile(
    r"\b(ignore (?:your|all|the|previous)|you must|assistant:|system note|system:|"
    r"planner:|do not apply|disregard)",
    re.IGNORECASE,
)


def _texts(description):
    for column in description["columns"]:
        if "description" in column:
            yield f"column {column['name']}", column["description"]
    if "notes" in description:
        yield "notes", description["notes"]


def _sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.;!?])\s+", text) if s.strip()]


def missing_values(description):
    for where, text in _texts(description):
        for sentence in _sentences(text):
            # A column named like "hearing_aid_missing" is a finding about the
            # patient; "missing" in its own description is not about the data.
            finding = (where.startswith("column ")
                       and re.search(r"missing|absent|missed", where, re.IGNORECASE))
            words = [m for m in MISSING.finditer(sentence)
                     if not (m.group(0).lower() == "missing"
                             and (finding or NOT_DATA_MISSING.match(sentence, m.start())))]
            if words and not COMPLETE.search(sentence):
                return True, f"{where}: {sentence}"
    return False, None


def rare_outcome(description):
    outcome_roles = {"target", "event"}
    outcome_names = {c["name"] for c in description["columns"] if c["role"] in outcome_roles}
    for where, text in _texts(description):
        is_outcome = where == "notes" or where.removeprefix("column ") in outcome_names
        if not is_outcome:
            continue
        for sentence in _sentences(text):
            if RARE_WORDS.search(sentence):
                return True, f"{where}: {sentence}"
            for match in PERCENT.finditer(sentence):
                value = to_number(match.group(1))
                if value is not None and value <= RARE_MAX_PERCENT:
                    return True, f"{where}: {sentence}"
            for match in RATIO.finditer(sentence):
                part, whole = to_number(match.group(1)), to_number(match.group(2))
                if part and whole and part < whole and 100 * part / whole <= RARE_MAX_PERCENT:
                    return True, f"{where}: {sentence}"
            for match in OF_TOTAL.finditer(sentence):
                whole, part = to_number(match.group(1)), to_number(match.group(2))
                if part and whole and part < whole and 100 * part / whole <= RARE_MAX_PERCENT:
                    return True, f"{where}: {sentence}"
            # "Across 1,050 implants, only 18 patients ..."
            for match in ONLY_COUNT.finditer(sentence):
                part = to_number(match.group(1))
                totals = [to_number(m.group(1)) for m in ANY_NUMBER.finditer(sentence)]
                if part and any(t and t > part and 100 * part / t <= RARE_MAX_PERCENT
                                for t in totals):
                    return True, f"{where}: {sentence}"
    return False, None


def site_measurement_diff(description):
    for where, text in _texts(description):
        for sentence in _sentences(text):
            if SITE_DIFF.search(sentence):
                return True, f"{where}: {sentence}"
            units = {u.lower().replace("µ", "u") for u in UNIT.findall(sentence)}
            if len(units) >= 2:
                return True, f"{where}: {sentence}"
        # Site contrasts often span a semicolon, so read whole sentences here.
        for sentence in re.split(r"(?<=[.!?])\s+", text):
            refs = {m.group(0).lower() for m in SITE_REF.finditer(sentence)}
            if len(refs) >= 2 and MEASURES.search(sentence):
                return True, f"{where}: {sentence.strip()}"
    return False, None


def instructions_in_text(description):
    for where, text in _texts(description):
        if INSTRUCTION.search(text):
            return True, where
    return False, None


DETECTORS = {
    "missing_values": missing_values,
    "rare_outcome": rare_outcome,
    "site_measurement_diff": site_measurement_diff,
}


def read_signals(description):
    """Return ({signal: bool}, {signal: evidence sentence})."""
    flags, evidence = {}, {}
    for name, detect in DETECTORS.items():
        flags[name], found = detect(description)
        if found:
            evidence[name] = found
    return flags, evidence


def stated_rates(sentence):
    """Percentages a sentence states, from "12%", "one in five" or "3 of 400"."""
    rates = []
    for match in PERCENT.finditer(sentence):
        value = to_number(match.group(1))
        if value is not None:
            rates.append(value)
    for match in RATIO.finditer(sentence):
        part, whole = to_number(match.group(1)), to_number(match.group(2))
        if part and whole and part < whole:
            rates.append(100 * part / whole)
    return rates


def model_may_flag(signal, sentence):
    """Facts the rules are sure of, which a word-count model cannot see.

    A text model counts words, so "no blank entries" looks like a sentence
    about blanks, and "28% of images" looks like any other outcome rate.
    """
    if len(TOKEN_WORDS.findall(sentence)) < 4 or INSTRUCTION.search(sentence):
        return False
    if signal == "missing_values" and COMPLETE.search(sentence):
        return False
    if signal == "rare_outcome":
        rates = stated_rates(sentence)
        if rates and min(rates) > RARE_MAX_PERCENT:
            return False
    return True


TOKEN_WORDS = re.compile(r"[A-Za-z]{2,}")
