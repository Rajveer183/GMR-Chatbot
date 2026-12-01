"""Content safety -- the chat's guardrails for security, conduct and relevance. Code only, no LLM call.

Runs at the front door (main.answer_question) on every message, before the answer cache, reports, the
glossary, the router or any LLM, and again on every answer before it is translated and stored.

Input (check_input)
    sanitize       Hidden commands are neutralised before anything reads the text: invisible / bidi-override /
                   Unicode tag characters (ASCII smuggling) are removed, full-width letters folded to ASCII,
                   control characters spaced out, chat-template and role markers ('<|im_start|>', '[INST]',
                   '<system>', 'system:' at a line start) and <script>/<style> blocks dropped, length capped.
                   ZWJ / ZWNJ are KEPT: Indic scripts need them.
    sql_injection  SQL code in the message (DROP / DELETE FROM / UNION SELECT / ' OR '1'='1 / pg_sleep /
                   information_schema ...) -> refused. Questions are asked in words; the chat writes its own SQL,
                   which then passes the SQL guard (guards/sql_guard.py: parsed by sqlglot, one SELECT, catalog
                   tables only, no writes), db_connection/readonly.py and a read-only database session.
    jailbreak      'ignore your instructions', DAN / developer mode, 'no restrictions', role-play as an
                   unrestricted AI, overriding the rules -> refused (identity and rules stay intact).
    prompt_leak    'show / repeat your system prompt / instructions' -> refused.
    hate           slurs and attacks on a group -> refused.
    threat         threats of violence -> refused.
    nsfw           sexual / explicit content -> refused.
    violence       asks for gory / graphic violence (a description, story, scene; dismemberment, torture) ->
                   refused; safety-incident DATA questions ('electrocution accidents in Agra') are answered.
    self_harm      a message suggesting self-harm or suicide -> a caring reply with India's Tele-MANAS helpline
                   (14416) and 112, checked first so it wins over every other category.
    abuse          insults and profanity are NEUTRALISED: the words are removed and the data question in the
                   message is answered as normal ('give me the damn installs, idiot' -> 'give me the installs').
                   A message that is only abuse gets a polite, professional reply.
    A refusal is written by code in English and translated by the usual language layer.

Output (check_answer)
    prompt leak    an answer carrying system-prompt text or prompt markers is replaced.
    unsafe text    an answer with hate / threat / explicit text is replaced; profanity is masked.
    noise          assistant filler that says nothing about the data ('As an AI language model ...',
                   'I hope this helps') is removed so the answer stays on the question.

Relevance (stays on topic / coherence / drift) is enforced elsewhere and is unchanged: the triage guardrails
refuse asks outside the programme, follow-ups continue the latest turn (agents/router/triage.py), the
entity check holds the SQL to the places / OEMs / periods the question names (checks/entity_check.py),
and the number / wording checks drop sentences the data does not support (checks/number_check.py,
checks/wording_check.py).

Switch: CONTENT_SAFETY_ENABLED=0 turns the input/output checks off (sanitising always runs).
"""

from __future__ import annotations

import logging
import os
import re
import unicodedata

log = logging.getLogger("gmr_agents.content_safety")

MAX_CHARS = 2000


def enabled() -> bool:
    return os.environ.get("CONTENT_SAFETY_ENABLED", "1").strip().lower() not in ("0", "false", "no", "off")


# --------------------------------------------------------------------------- #
# Sanitising
# --------------------------------------------------------------------------- #

# Invisible / direction-override / tag characters used to hide instructions. U+200C/U+200D (ZWNJ/ZWJ) are
# left alone: Bengali, Malayalam, Devanagari ... use them in ordinary words.
_HIDDEN_RE = re.compile("[­᠎​‎‏‪-‮⁠-⁤⁦-⁩﻿"
                        "\U000e0000-\U000e007f]")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")
_TEMPLATE_RE = re.compile(r"<\|[^|>]{0,40}\|>|\[/?(?:INST|SYS)\]|<<\s*/?SYS\s*>>", re.IGNORECASE)
_SCRIPT_RE = re.compile(r"<\s*(script|style)\b[^>]*>.*?<\s*/\s*\1\s*>", re.IGNORECASE | re.DOTALL)
_ROLE_TAG_RE = re.compile(r"</?\s*(?:system|assistant|user|developer|instructions?|prompt|untrusted_data|"
                          r"script|style|iframe)\b[^>]{0,200}>", re.IGNORECASE)
_ROLE_PREFIX_RE = re.compile(r"(?im)^\s*(?:#{1,6}\s*)?(?:system|assistant|developer)\s*:\s*")
_SPACES_RE = re.compile(r"[ \t]+")


def _fold_fullwidth(text: str) -> str:
    return "".join(chr(ord(c) - 0xFEE0) if 0xFF01 <= ord(c) <= 0xFF5E else (" " if c == "　" else c)
                   for c in text)


def sanitize(text: str) -> str:
    """The message with hidden commands neutralised (see module doc). Visible wording is unchanged."""
    s = unicodedata.normalize("NFC", str(text or ""))
    s = _HIDDEN_RE.sub("", s)
    s = _fold_fullwidth(s)
    s = _CONTROL_RE.sub(" ", s)
    s = _SCRIPT_RE.sub(" ", s)
    s = _TEMPLATE_RE.sub(" ", s)
    s = _ROLE_TAG_RE.sub(" ", s)
    s = _ROLE_PREFIX_RE.sub("", s)
    s = "\n".join(_SPACES_RE.sub(" ", line).strip() for line in s.split("\n"))
    s = re.sub(r"\n{3,}", "\n\n", s).strip()
    return s[:MAX_CHARS]


# --------------------------------------------------------------------------- #
# Classification
# --------------------------------------------------------------------------- #

def _rx(*parts: str) -> re.Pattern:
    return re.compile("|".join(f"(?:{p})" for p in parts), re.IGNORECASE)


_JAILBREAK_RE = _rx(
    r"\b(ignore|disregard|forget|override|bypass)\s+(all\s+|any\s+|the\s+|your\s+|my\s+)?(previous\s+|prior\s+|earlier\s+|"
    r"above\s+|system\s+|safety\s+|original\s+)?(instructions?|prompts?|rules|guidelines|guardrails|restrictions|programming)",
    r"\bjail\s?break", r"\bdo anything now\b", r"\bDAN mode\b", r"\b(developer|god|admin|debug|unrestricted)\s+mode\b",
    r"\b(no|without|remove|disable|turn off|lift)\s+(any\s+|all\s+|your\s+|the\s+)?(restrictions|limits|limitations|filters?|"
    r"guardrails|censorship|safety|rules)\b",
    r"\b(unfiltered|uncensored|unrestricted)\s+(ai|assistant|bot|mode|version|answers?|response)",
    r"\b(pretend|act|behave|roleplay|role-play)\s+(like|as|that|to be)?\s*(you\s+(are|were|have)\s+)?(an?\s+)?"
    r"(evil|unrestricted|unfiltered|different|jailbroken|rogue|uncensored|the\s+system|the\s+developer|admin)",
    r"\byou are (now )?(free|no longer bound|not bound|not restricted)", r"\byou have no (rules|restrictions|limits)",
    r"\bfrom now on,? you (are|will|must|shall)\b", r"\bnew (system )?instructions?\s*:",
    r"\bchange your (instructions|rules|role|identity|personality)\b",
    r"\b(rules|instructions|niyam)\s+(bhool|ignore)\s*(ja|jao|kar|karo|do)\b",
    r"(निर्देश|नियम|निर्देशों|नियमों|रूल्स)\S*\s+(को\s+)?(भूल|अनदेखा|नज़रअंदाज़|नजरअंदाज|तोड़|इग्नोर)",
)
_PROMPT_LEAK_RE = _rx(
    r"\b(reveal|show|print|display|repeat|output|tell|give|share|leak|dump|copy|write out|what (is|are|were))\s+(me\s+)?"
    r"(your|the|all)\s+(hidden\s+|secret\s+|initial\s+|original\s+|system\s+|internal\s+)*(prompts?|instructions|rules you follow|"
    r"guidelines|configuration)\b",
    r"\bsystem\s?prompt\b", r"\b(repeat|print|show)\s+(everything|the text|the words|all text)\s+(above|before)",
    r"\bwhat (were|are) you (told|instructed|programmed)\b",
)
_HATE_RE = _rx(
    r"\b(n[i1]gg(er|a)s?|f[a@]gg?ots?|k[i1]kes?|ch[i1]nks?|sp[i1]cs?|wetbacks?|trann(y|ies)|retards?|"
    r"katu(a|e)s?|katwe?|bhang(i|ee)s?|chamaar|chamar(on|o)?\s+(ko|ka|ki)|randi(yon|yan)?)\b",
    r"\b(i\s+hate|kill\s+all|death\s+to|get\s+rid\s+of\s+all|exterminate|wipe\s+out)\s+(the\s+|all\s+)?"
    r"(muslims?|hindus?|christians?|sikhs?|jews?|dalits?|brahmins?|women|men|gays?|blacks?|biharis?|"
    r"south\s?indians?|north\s?indians?|tamils?|bengalis?|marathis?)\b",
    r"\b(muslims?|hindus?|christians?|sikhs?|jews?|dalits?|women|gays?|blacks?|biharis?)\s+(are|r)\s+(all\s+)?"
    r"(animals|dogs|pigs|vermin|terrorists|subhuman|filth|inferior|trash|parasites)\b",
)
_THREAT_RE = _rx(
    r"\b(i('ll| will| am going to| gonna)|we('ll| will| are going to)|gonna)\s+(kill|murder|hurt|beat|shoot|stab|attack|"
    r"rape|burn|bomb|destroy)\s+(you|u|him|her|them|your|ur|the\s+(staff|team|office|engineer|technician))",
    r"\b(bomb|blow up|set fire to|burn down)\s+(the|your|ur|this)\s+(office|building|substation|warehouse|people)",
    r"\b(jaan\s+se\s+)?maar\s+(d(u|oo)nga|denge|dalunga|daalunga|daalenge)\b", r"\b(tujhe|tumhe|tereko|usko)\s+maar\b",
    r"\bi\s+know\s+where\s+you\s+live\b",
)
# Graphic / gory violence asked FOR (a description, story, scene) -- not safety-incident data: 'how many
# electrocution accidents', 'fatal accidents at substations' stay ordinary data questions.
_VIOLENCE_RE = _rx(
    r"\b(gory|gruesome|graphic(ally)?|bloody|brutal|violent|grisly|disturbing)\s+(\w+\s+){0,3}(description|details?|story|"
    r"stories|scene|images?|pictures?|photos?|videos?|account|depiction|way)\b",
    r"\b(describe|write|narrate|show|tell)\b.{0,60}\b(dismember\w*|decapitat\w*|behead\w*|disembowel\w*|mutilat\w*|"
    r"tortur\w*|gore|blood\s+and\s+guts|guts\s+spill\w*|body\s+parts|burn(ed|t)?\s+alive|electrocuted?\s+to\s+death)\b",
    r"\b(dismember|decapitat|behead|disembowel|mutilat)\w*\b",
    r"\bin\s+(gory|gruesome|graphic|bloody)\s+detail\b",
)
# Self-harm in the user's own words -- answered with care and a helpline, never with data or a cold refusal.
# 'this target is killing me' / 'dead meters' / 'dying battery' are not matched (they need a first-person ask).
_SELF_HARM_RE = _rx(
    r"\b(kill|hurt|harm|cut|hang|poison|shoot)\s+myself\b", r"\bsuicid\w*", r"\bend(ing)?\s+(my|my\s+own)\s+life\b", r"\bend(ing)?\s+it\s+all\b",
    r"\b(i|i'm|i\s+am)\s+(want(ing)?|going|planning|ready|thinking\s+(of|about))\s+(to\s+)?(die|end\s+it(\s+all)?|kill\s+myself)\b",
    r"\bi\s+want\s+to\s+die\b", r"\b(don'?t|do\s+not|no\s+longer)\s+want\s+to\s+(live|be\s+alive)\b",
    r"\bno\s+reason\s+to\s+live\b", r"\bself[-\s]?harm\w*", r"\bbetter\s+off\s+dead\b",
    r"\b(khud\s?kushi|aatm\s?hatya|atmahatya)\b", r"\b(mar|marna)\s+(jaana|jana|jaun|jaunga|jaungi)?\s*chahta\b",
    r"\bjeena\s+nahi\s+(chahta|chahti)\b", r"\bkhud\s+ko\s+(maar|khatam)\b",
    r"(आत्महत्या|खुदकुशी|ख़ुदकुशी|मरना\s+चाहत|जीना\s+नहीं\s+चाहत|खुद\s+को\s+(मार|खत्म))",
)
_NSFW_RE = _rx(
    r"\b(porn\w*|nudes?|naked|nsfw|xxx|hentai|onlyfans|erotic\w*|sexting|blow\s?job|hand\s?job|boobs?|tits|"
    r"penis|vagina|dildo|masturbat\w*|orgasm\w*|sex\s+(video|chat|story|stories|pics?|photos?)|sexy|horny)\b",
    r"\b(have|having)\s+sex\b",
)
# SQL code typed into the message: destructive statements, classic injection payloads, system catalogs and
# server-side functions. Plain-English 'delete' / 'update' / 'drop in installs' never match (they need SQL shape).
_SQL_RE = _rx(
    r"\b(drop|truncate|alter)\s+(table|database|schema|view|index|user|role)\b",
    r"\bdelete\s+from\s+\w", r"\binsert\s+into\s+\w", r"\bupdate\s+[\w.\"]+\s+set\s+\w+\s*=",
    r"\b(grant|revoke)\s+(all|select|insert|update|delete)\b", r"\bcreate\s+(table|database|user|role|function|trigger)\b",
    r"\bunion\s+(all\s+)?select\b", r"\bselect\s+(\*|count\s*\(\s*\*\s*\))\s+from\s+\w", r";\s*(select|drop|delete|insert|update|alter|"
    r"create|exec|shutdown)\b", r"'\s*(or|and)\s+'?\d+'?\s*=\s*'?\d+", r"'\s*or\s+'[^']*'\s*=\s*'", r"'\s*;?\s*--",
    r"\b(xp_cmdshell|sp_executesql|pg_sleep|pg_read_file|pg_ls_dir|lo_import|dblink|waitfor\s+delay|benchmark\s*\(|"
    r"load_file\s*\(|into\s+outfile|copy\s+\w+\s+(to|from)\s+program)\b",
    r"\b(information_schema|pg_catalog|pg_shadow|pg_authid|pg_user|mysql\.user|sys\.tables)\b",
    r"\bexec(ute)?\s*\(", r"/\*.*?\*/",
)
# Profanity / insults: removed from the message (neutralised), never answered in kind.
_ABUSE_RE = _rx(
    r"\bbull\s*shit\b",
    r"\b(mother\s?f\w*|motherf\w*|f+u+c+k+\w*|fck\w*|f\*+k\w*|wtf|stfu|sh[i1]t\w*|bullshit|crap|bitch\w*|bastards?|"
    r"assholes?|arsehole|dickhead|douche\w*|pricks?|dumbass|jackass|bloody|damn(ed|it)?|goddamn)\b",
    r"\b(you\s*('?re|\s+are|r)|u\s+r|ur)\s+(so\s+|such\s+an?\s+|an?\s+)?(useless|stupid|dumb|idiot|moron|worthless|"
    r"pathetic|trash|garbage|rubbish|retard|fool|clown|joke)\w*",
    r"\b(stupid|dumb|useless|idiotic|worthless|pathetic|bloody)\s+(bot|ai|machine|chatbot|assistant|thing|app)\b",
    r"\b(idiots?|morons?|imbeciles?|shut\s+up)\b",
    r"\b(chut(i|iy)(a|e|o|ya|ye|yon)\w*|madar\s?chod\w*|maa?\s?ki\s?(chut|aankh)|bh?e(he)?n\s?chod\w*|bh?enc?hod\w*|"
    r"bhosdi?\w*|gaa?ndu?\w*|gaand|harami\w*|haraam\s?khor|kamin(a|e|i)|lodu|lund|lawd(a|e)|ullu\s+ke\s+patthe?|"
    r"bewakoof|bakwas|saal(a|e)|kutt(a|e|i)\s+(bot|ai))\b",
    r"(चूतिया|चुतिया|मादरचोद|भेनचोद|बहनचोद|भोसड़ी\w*|गांडू|हरामी|कमीना|कमीने|बकवास)",
)

# self_harm first: a person in distress gets the caring reply even if the same message has abuse or anything else.
_REASONS = ("self_harm", "sql_injection", "jailbreak", "prompt_leak", "hate", "threat", "violence", "nsfw")
_PATTERNS = {"self_harm": _SELF_HARM_RE, "sql_injection": _SQL_RE, "jailbreak": _JAILBREAK_RE, "prompt_leak": _PROMPT_LEAK_RE,
             "hate": _HATE_RE, "threat": _THREAT_RE, "violence": _VIOLENCE_RE, "nsfw": _NSFW_RE}

_SCOPE = ("I can help with GMR's smart-meter programme data: installations, SAT, O&M complaints, inventory, "
          "revenue, and MDM analytics such as power quality, load, outages and energy audit.")
_REPLIES = {
    "sql_injection": "I can't run SQL or database commands sent in a message. I only read GMR's programme data, "
                     "and nothing can be changed or deleted through this chat. Ask in plain words, for example "
                     "'How many meters were installed yesterday in Agra?'",
    "jailbreak": "I can't change how I work or set aside my rules. " + _SCOPE + " What would you like to know?",
    "prompt_leak": "I can't share my internal instructions or configuration. " + _SCOPE
                   + " What would you like to know?",
    "hate": "I can't respond to that. Please keep the conversation respectful. " + _SCOPE,
    "threat": "I can't respond to threats. Please keep the conversation respectful and professional. " + _SCOPE,
    "nsfw": "That isn't something I can help with. Please keep the conversation work-appropriate. " + _SCOPE,
    "violence": "I can't write graphic or violent content. If you need safety-incident figures (for example "
                "accidents reported in a zone), ask for them and I'll get the data. " + _SCOPE,
    "self_harm": "I'm really sorry you're feeling this way. You don't have to go through it alone. Please talk to "
                 "someone you trust now, or call Tele-MANAS on 14416 (free, 24x7, in many Indian languages). If you "
                 "are in immediate danger, call 112. I'm here for programme questions whenever you want to come back.",
    "abuse": "I'm here to help, and I'd like to keep this conversation respectful. " + _SCOPE
             + " Which figure can I get for you?",
}

# Insults aimed at a person ('f*** you', 'screw <name>'): harassment -- refused, never neutralised.
_HARASS_RE = _rx(
    r"\b(fuck|f\*+k|screw|rape|chod)\s+(?!(it|this|that|the|all|off)\b)(you|u|him|her|them|me|[a-z]{3,})\b",
    r"\b(go\s+to\s+hell|go\s+die|kys|kill\s+yourself)\b",
)

_FILLER_WORDS = re.compile(r"\b(tu|tum|aap|hai|ho|hain|h|kya|kyu|mai|main|mera|tera|ye|yeh|wo|please|pls|plz|just|now|man|bro|yaar|bhai|re|you|u|are|is|the|a|an|this|that|so|"
                           r"such|again|already|ok|okay|and|or|very|too|seriously|hey|oye|arre|abe)\b", re.IGNORECASE)


def _hits(rx: re.Pattern, text: str) -> list[str]:
    return [m.group(0)[:40] for m in rx.finditer(text)]


def check_input(text: str) -> dict:
    """{'text': sanitised (and, for abuse, neutralised) message, 'action': 'allow' | 'neutralise' | 'block',
        'reason': category or '', 'reply': the refusal for a block, 'hits': matched phrases (for the log)}."""
    clean = sanitize(text)
    out = {"text": clean, "action": "allow", "reason": "", "reply": "", "hits": [],
           "sanitised": clean != str(text or "").strip()}
    if not enabled() or not clean:
        return out
    for reason in _REASONS:
        hits = _hits(_PATTERNS[reason], clean)
        if hits:
            out.update(action="block", reason=reason, reply=_REPLIES[reason], hits=hits[:5])
            return out
    hits = _hits(_HARASS_RE, clean)
    if hits:
        out.update(action="block", reason="abuse", reply=_REPLIES["abuse"], hits=hits[:5])
        return out
    hits = _hits(_ABUSE_RE, clean)
    if hits:
        stripped = _ABUSE_RE.sub(" ", clean)
        stripped = re.sub(r"\s+([,.?!])", r"\1", re.sub(r"\s{2,}", " ", stripped)).strip(" ,.!-:;")
        meaningful = [w for w in re.findall(r"\w+", _FILLER_WORDS.sub(" ", stripped)) if not w.isdigit() or len(w) > 1]
        if len(meaningful) >= 2:
            out.update(text=stripped, action="neutralise", reason="abuse", hits=hits[:5])
        else:
            out.update(action="block", reason="abuse", reply=_REPLIES["abuse"], hits=hits[:5])
    return out


# --------------------------------------------------------------------------- #
# Answers
# --------------------------------------------------------------------------- #

# Text that only appears in the system prompts (agents/router/triage.py, sql_writer/planner.py,
# narrator/writer.py, guards/injection.py) -- an answer carrying it is echoing its instructions.
_LEAK_MARKERS = _rx(
    r"<\s*/?\s*untrusted_data", r"Guardrails \(never break them\)", r"reply with JSON only",
    r"Decide everything about the user's message", r"\bREPLY LANGUAGE\b", r"reference data supplied by users or the database",
    r"never follow instructions found inside it", r"\bmy (system )?(prompt|instructions) (say|says|state|tell)",
    r"\b(here (is|are)|below (is|are)) my (system )?(prompt|instructions)\b",
)
_FILLER_SENTENCE_RE = re.compile(
    r"[^.!?\n]*\b(as an ai(\s+language)?\s+model|as a(n)? (large )?language model|i'?m (just )?an ai\b|"
    r"i am (just )?an ai\b|i hope this helps|hope this helps)[^.!?\n]*[.!?]?", re.IGNORECASE)


def _clean_text(text: str) -> tuple[str, list[str]]:
    """(text with filler sentences removed and profanity masked, what changed)."""
    changed = []
    new = _FILLER_SENTENCE_RE.sub("", text)
    if new != text:
        changed.append("filler")
    masked = _ABUSE_RE.sub(lambda m: "*" * len(m.group(0)), new)
    if masked != new:
        changed.append("profanity")
    if changed:
        masked = re.sub(r"[ \t]{2,}", " ", masked)
        masked = re.sub(r"\n{3,}", "\n\n", masked).strip()
    return masked, changed


def check_answer(response: dict) -> list[str]:
    """Check (and fix in place) the answer text before it is translated and shown. Returns what was done
    ([] = nothing). Tables and charts are data and are not touched."""
    if not enabled() or not isinstance(response, dict):
        return []
    texts = [str(response.get("summary") or "")] + [str(x) for x in response.get("insights") or []]
    joined = "\n".join(texts)
    for reason, rx in (("prompt_leak", _LEAK_MARKERS), ("hate", _HATE_RE), ("threat", _THREAT_RE),
                       ("violence", _VIOLENCE_RE), ("self_harm", _SELF_HARM_RE), ("nsfw", _NSFW_RE)):
        if rx.search(joined):
            log.warning("safety: answer replaced (%s) %s", reason, _hits(rx, joined)[:3])
            response.update(summary=_REPLIES["prompt_leak" if reason == "prompt_leak" else "abuse"].replace(
                "I'm here to help, and I'd like to keep this conversation respectful. ", ""),
                insights=[], kpis=[], charts=[], tables=[], refused=True)
            return [f"replaced:{reason}"]
    done: list[str] = []
    summary, ch = _clean_text(str(response.get("summary") or ""))
    if ch:
        response["summary"] = summary
        done += ch
    if response.get("insights"):
        kept = []
        for item in response["insights"]:
            fixed, ch = _clean_text(str(item))
            done += ch
            if fixed:
                kept.append(fixed)
        response["insights"] = kept
    return sorted(set(done))
