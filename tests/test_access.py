from cited.access import Access, Allowance


def test_a_visitor_gets_a_number_of_questions_per_hour() -> None:
    now = [0.0]
    allowance = Allowance(per_hour=2, per_day=100, clock=lambda: now[0])
    assert [allowance.take("a"), allowance.take("a"), allowance.take("a"), allowance.take("b")] == [True, True, False, True]
    now[0] = 3601
    assert allowance.take("a")


def test_all_visitors_share_a_number_of_questions_per_day() -> None:
    now = [0.0]
    allowance = Allowance(per_hour=100, per_day=3, clock=lambda: now[0])
    assert [allowance.take(who) for who in "abcd"] == [True, True, True, False]
    now[0] = 86401
    assert allowance.take("d")


def test_a_refused_question_does_not_count() -> None:
    now = [0.0]
    allowance = Allowance(per_hour=1, per_day=100, clock=lambda: now[0])
    assert allowance.take("a")
    now[0] = 3000
    assert not allowance.take("a")
    now[0] = 3601
    assert allowance.take("a")


def test_without_numbers_there_is_no_limit() -> None:
    allowance = Allowance(per_hour=0, per_day=0)
    assert all(allowance.take("a") for _ in range(500))


def test_the_settings_come_from_the_environment() -> None:
    assert Access.from_env({}) == Access(demo=False, per_hour=0, per_day=0, key_header="")
    env = {"CITED_DEMO": "1", "CITED_PER_HOUR": "12", "CITED_PER_DAY": "150", "CITED_KEY_HEADER": "x-token"}
    assert Access.from_env(env) == Access(demo=True, per_hour=12, per_day=150, key_header="x-token")
