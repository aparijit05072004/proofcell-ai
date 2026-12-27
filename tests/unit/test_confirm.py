from decimal import Decimal

import pytest

from proofcell.agents.confirm import Vote, agree, key_figure, winner


@pytest.mark.parametrize(("answer", "found", "results", "key"), [
    ("Revenue in 2019 was 1,250.", True, [], "1250"),
    ("It rose from 100 to 125, i.e. by 25%.", True, ["25"], "25"),          # the result, not its operands
    ("It rose by 25%.", True, ["25", "7"], "25"),                          # a result the text does not state is ignored
    ("The rate is (calculation failed).", True, [], None),
    ("Revenue in 2019 was 1,250.", False, [], None),
    ("The report does not say.", True, [], None)])
def test_key_figure(answer, found, results, key):
    assert key_figure(answer, "What was it in 2019?", found, results) == (Decimal(key) if key else None)


def test_agreement_ignores_units_and_rounding_but_not_missing_figures():
    assert agree(Decimal("21234"), Decimal("21.234")) and agree(Decimal("48.18"), Decimal("48.2"))
    assert not agree(Decimal("21234"), Decimal("21243")) and not agree(None, None)


def test_the_largest_group_wins_and_a_tie_goes_to_the_earlier_vote():
    votes = [Vote(n, Decimal(k) if k else None) for n, k in (("base", "5"), ("page", "7"), ("s1", None), ("second", "7"))]
    assert winner(votes).name == "page"
    assert winner(votes[:2]).name == "base" and winner([Vote("base", None)]) is None
