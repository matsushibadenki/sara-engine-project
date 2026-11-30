def test_calendar_slot_ceiling_includes_both_dates_and_leap_day():
    from sara_engine.evaluation.calendar_slot_ceiling import calendar_slot_ceiling

    assert calendar_slot_ceiling("2024-02-28", "2024-03-01", 600) == 432
    assert calendar_slot_ceiling("2024-01-01", "2025-05-02", 600) == 70272
    assert calendar_slot_ceiling("2024-01-01", "2025-05-01", 600) == 70128
