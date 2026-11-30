"""30 Nov: near-JSON model replies (3% of tokens since 13 Nov were thrown away as bad_json) are repaired
string-aware -- only after strict parsing fails, so every reply that parses today is read as before."""

import json

from shared.llm_gateway import _loads, extract_json

BS = "\\"


def test_raw_newlines_inside_sql_string():
    text = '{"reasoning": "r", "sql": "WITH m AS (\n  SELECT 1\n)\nSELECT * FROM m"}'
    assert extract_json(text, ("sql",))["sql"] == "WITH m AS (\n  SELECT 1\n)\nSELECT * FROM m"


def test_invalid_single_quote_escape():
    text = '{"reasoning": "The ' + BS + "'this month" + BS + "' filter\", \"sql\": \"SELECT 'x'\"}"
    assert extract_json(text, ("sql",)) == {"reasoning": "The 'this month' filter", "sql": "SELECT 'x'"}


def test_other_invalid_escapes_keep_their_backslash():
    # a SQL regex written with a single backslash (invalid JSON) must keep it: '\d+' stays '\d+', not 'd+'
    text = '{"sql": "SELECT REGEXP_REPLACE(x, ' + "'" + BS + "d+', '')\n FROM t\"}"
    assert extract_json(text, ("sql",))["sql"] == "SELECT REGEXP_REPLACE(x, '" + BS + "d+', '')\n FROM t"


def test_bare_key_quoted_but_string_text_untouched():
    text = '{"kind": "data", parts: [], "question": "note: keep, x: y"}'
    assert extract_json(text) == {"kind": "data", "parts": [], "question": "note: keep, x: y"}


def test_object_wrapped_in_list_is_unwrapped():
    assert extract_json('[\n  {\n    "kind": "explain",\n    "question": "How is the defect rate calculated?"\n  }\n]') \
        == {"kind": "explain", "question": "How is the defect rate calculated?"}
    assert extract_json('[{"a": 1}, {"b": 2}]') == [{"a": 1}, {"b": 2}]  # not one object: left as it is


def test_yaml_dash_before_key_dropped():
    text = '{\n  "named": "AL1157049",\n  - "topics": [\n    "meter_lookup"\n  ],\n  "note": "a - b", "n": -5\n}'
    assert extract_json(text) == {"named": "AL1157049", "topics": ["meter_lookup"], "note": "a - b", "n": -5}


def test_valid_json_and_garbage_unchanged():
    valid = '{"a": "x' + BS + 'ny", "b": [1, 2], "c": null}'
    assert _loads(valid) == json.loads(valid)
    assert extract_json("not json at all") is None
