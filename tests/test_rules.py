"""Independent parser vectors are confined to tests; the image generator does not import them."""
import pytest

from screening.rules import (check_digit, compare, evaluate, finding, normalize_name,
                             parse_mrz, rollup, score, validate_verhoeff)


TD3 = ["P<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<",
       "L898902C36UTO7408122F1204159ZE184226B<<<<<10"]
MRVA = ["V<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<",
        "L898902C<3UTO6908061F9406236ZE184226B<<<<<<<"]
MRVB = [MRVA[0][:36], MRVA[1][:36]]


def document(kind="Passport", **fields):
    return {"type":kind, "fields":{k: {"value": v, "confidence":95} for k,v in fields.items()}}


@pytest.mark.parametrize("lines,profile", [(TD3,"TD3"), (MRVA,"MRV-A"), (MRVB,"MRV-B")])
def test_icao_vectors(lines, profile):
    parsed = parse_mrz(lines)
    assert parsed["profile"] == profile
    assert all(parsed["checks"].values())
    assert ("composite" in parsed["checks"]) == (profile == "TD3")
    assert normalize_name(parsed["name"]) == "anna maria eriksson"
    assert check_digit("520727") == "3"


@pytest.mark.parametrize("lines", [[], [TD3[0],TD3[1][:-1]], ["X"+TD3[0][1:],TD3[1]],
                                  [TD3[0],TD3[1][:15]+"O"+TD3[1][16:]]])
def test_rejects_unsupported_or_confused_text(lines):
    with pytest.raises(ValueError):
        parse_mrz(lines)


def test_unused_optional_td3_accepts_zero_or_filler():
    for digit in "0<":
        line = TD3[1][:28] + "<"*14 + digit
        composite = check_digit(line[:10] + line[13:20] + line[21:])
        assert all(parse_mrz([TD3[0], line + composite])["checks"].values())


def test_confidence_confirmation_and_override():
    doc = document(name="ANNA MARIA ERIKSSON",number="L898902C3",dob="1974-08-12",
                   expiry="2012-04-15",nationality="UTO",sex="F")
    doc.update(mrz=TD3, mrz_confidence=95)
    assert score(evaluate(doc))["level"] == "Low"
    doc["mrz"] = [TD3[0], TD3[1][:9]+"0"+TD3[1][10:]]
    inconclusive = score(evaluate(doc))
    assert inconclusive["level"] == "Unassessed" and not inconclusive["overrides"]
    doc["mrz_confirmed"] = True
    certain = score(evaluate(doc))
    assert certain["total"] == 60 and certain["baseline"] == 40
    doc.update(mrz_confirmed=False, mrz_confirmed_fields=["number"])
    assert score(evaluate(doc))["total"] == 60
    doc["mrz_confidence"] = 30
    assert score(evaluate(doc))["level"] == "Unassessed"


def test_optional_visa_number_semantics():
    visa = document("Visa",name="ANNA MARIA ERIKSSON",number="V12345",dob="1969-08-06",valid_until="1994-06-23")
    visa.update(mrz=MRVA, mrz_confidence=95)
    assert not any(f["rule_id"]=="zone.number" for f in evaluate(visa))
    visa["fields"]["profile"] = {"value":"Visual only","confidence":95}
    visa["mrz"] = []
    assert next(f for f in evaluate(visa) if f["rule_id"]=="mrz.profile")["outcome"] == "not applicable"


def test_partial_and_ambiguous_dates():
    doc = document(dob="1974",expiry="2012-04-15")
    doc.update(mrz=TD3,mrz_confidence=95)
    assert next(f for f in evaluate(doc) if f["rule_id"]=="zone.dob")["outcome"]=="uncertain"
    assert parse_mrz(TD3)["dob"] == "740812"
    left = document(dob="1992-01-03")
    assert next(f for f in compare([left,document("Aadhaar",yob="1992")]) if f["field"]=="dob")["outcome"]=="uncertain"
    assert next(f for f in compare([left,document("Aadhaar",yob="1991")]) if f["field"]=="dob")["outcome"]=="fail"


def test_records_are_separate_and_only_exact_keys_promote():
    exact = document(name="LYRA TEAL",number="R78346219")
    possible = document(name="LYRA TEAL",number="T38547261")
    lost = document(name="OTHER NAME",number="J64287315")
    assert score(evaluate(exact))["total"] == 60
    assert "Possible match" in next(f for f in evaluate(possible) if f["rule_id"]=="records.watchlist")["explanation"]
    assert not score(evaluate(possible))["overrides"]
    assert score(evaluate(lost))["overrides"] == ["Confirmed simulated lost/stolen register match"]
    assert all(f["source"]=="Simulated" and f["outcome"]=="unavailable"
               for f in evaluate(exact,False) if f["group"]=="records")


def test_correction_reuses_evidence_and_cross_comparison():
    a = document(name="LÉA VAL",dob="1993-01-02",number="ABC")
    b = document("Visa",name="Le\u0301a Val",dob="1993-01-02",linked_passport="ABD")
    for i,doc in enumerate((a,b)):
        doc["id"] = str(i)
    assert [f["outcome"] for f in compare([a,b])] == ["pass","pass","fail"]
    b["fields"]["linked_passport"]["reviewer_value"]="ABC"
    assert all(f["outcome"]=="pass" for f in compare([a,b]))
    assert b["fields"]["linked_passport"]["value"] == "ABD"
    b["fields"]["name"]["value"]="Val Léa"
    assert compare([a,b])[0]["outcome"]=="uncertain"
    b["fields"]["name"]["confidence"]=30
    assert compare([a,b])[0]["points"]==0


def test_group_caps_and_case_aggregation():
    fs=[finding("text","fail","text",group="visual",points=20),finding("stamp","fail","stamp",group="visual",points=20)]
    issue=finding("cross.dob","fail","date conflict",field="dob",group="cross",points=20)
    assert score(fs)["total"]==25
    assert rollup([{"findings":fs},{"findings":fs}],[issue,issue])["total"]==45
    assert score([finding("quality","uncertain","blur")])["level"]=="Unassessed"
    assert rollup([],[])["coverage"]==0


def test_verhoeff_in_memory():
    prefix = "7" + "0" * 10
    candidates = [prefix+str(i) for i in range(10)]
    assert sum(map(validate_verhoeff,candidates)) == 1
    assert not validate_verhoeff("XXXX XXXX 3456")


def test_no_cross_case_comparison_or_double_counting():
    doc = document(number="ABC")
    other = document("Visa",linked_passport="DEF")
    doc.update(id="a",case_id="first")
    other.update(id="b",case_id="second")
    assert compare([doc,other]) == []
    other["case_id"] = "first"
    doc["findings"]=[finding("zone.number","fail","Mismatch",field="number",points=30)]
    s = rollup([doc,other],compare([doc,other]))
    assert s["total"] == 30


def test_bad_capture_does_not_confirm_records_match():
    doc = document(name="LYRA TEAL",number="R78346219")
    doc["poor_capture"] = True
    assert not score(evaluate(doc))["overrides"]


def test_impossible_printed_dates_and_optional_chronology(monkeypatch):
    visa=document("Visa",valid_from="2027-02-30",valid_until="2027-06-15",linked_passport="ABC")
    assert any(f["rule_id"]=="date.valid_from" and f["outcome"]=="uncertain" for f in evaluate(visa))
    passport=document(expiry="2026-12-01",number="ABC")
    monkeypatch.setenv("VISA_CHRONOLOGY_CUE","0")
    assert not any(f["rule_id"]=="cross.chronology" for f in compare([passport,visa]))
    monkeypatch.setenv("VISA_CHRONOLOGY_CUE","1")
    assert any(f["rule_id"]=="cross.chronology" and f["points"]==0 for f in compare([passport,visa]))
