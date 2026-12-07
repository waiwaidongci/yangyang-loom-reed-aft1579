import numpy as np
import pytest
from pydantic import ValidationError

from src.domain.weaving import (
    BURR,
    CANCELLED,
    CLEAN,
    PARTIAL,
    PENDING,
    InspectionRecord,
    Piece,
    ReedLife,
    StartLog,
    canonical_orders,
    conditional_survival,
    evaluate_order,
    evaluate_orders,
    reconcile_inspection,
    recommend,
    validate_pieces,
)


def make_pieces(loose_len=50.0, set_len=40.0):
    return [
        Piece(id="L", kind="loose", length_m=loose_len),
        Piece(id="A", kind="set", length_m=set_len),
        Piece(id="B", kind="set", length_m=set_len),
    ]


def make_reed(shape=2.2, scale=200.0, age=60.0):
    return ReedLife(shape=shape, scale_m=scale, age_m=age)


def test_contract_requires_one_loose_and_two_set_pieces():
    with pytest.raises(ValueError):
        validate_pieces([Piece(id="L", kind="loose", length_m=10),
                         Piece(id="A", kind="set", length_m=10)])
    with pytest.raises(ValueError):
        validate_pieces([
            Piece(id="L1", kind="loose", length_m=10),
            Piece(id="L2", kind="loose", length_m=10),
            Piece(id="A", kind="set", length_m=10),
        ])
    with pytest.raises(ValueError):
        validate_pieces([
            Piece(id="L", kind="loose", length_m=10),
            Piece(id="A", kind="set", length_m=10),
            Piece(id="A", kind="set", length_m=10),
        ])


def test_piece_bounds():
    with pytest.raises(ValidationError):
        Piece(id="L", kind="loose", length_m=0)
    with pytest.raises(ValidationError):
        ReedLife(shape=0, scale_m=100, age_m=0)


def test_canonical_orders_cover_all_loose_positions():
    orders = canonical_orders(make_pieces())
    assert orders == [["L", "A", "B"], ["A", "L", "B"], ["A", "B", "L"]]
    assert [evaluate_order(make_reed(), make_pieces(), order)["loose_position"]
            for order in orders] == [1, 2, 3]


def test_conditional_survival_matches_weibull_curve():
    reed = make_reed()
    s = reed.scale_m
    k = reed.shape
    expected = np.exp(-(((reed.age_m + 80) / s) ** k - (reed.age_m / s) ** k))
    assert conditional_survival(reed, 80) == pytest.approx(expected, rel=1e-12)
    assert conditional_survival(reed, 0) == pytest.approx(1.0)


def test_evaluation_probabilities_partition_and_order_relations():
    reed = make_reed()
    pieces = make_pieces()
    results = evaluate_orders(reed, pieces)
    for result in results:
        # Burr mass in the three pieces plus the chance of finishing all three clean equals one.
        assert sum(result["piece_burr_probability"]) + result["clean_through_probability"][-1] \
            == pytest.approx(1.0, abs=2e-6)
        assert result["clean_through_probability"] == sorted(result["clean_through_probability"], reverse=True)
        assert 0 < result["expected_loose_meters"] <= result["loose_length_m"]
        assert 0 < result["set_probability"] < 1
        assert result["expected_accepted_meters"] == pytest.approx(
            result["expected_loose_meters"] + result["expected_set_meters"])

    loose_first, loose_middle, loose_last = results
    # The later the loose piece starts, the less burr-free loose cloth survives.
    assert loose_first["expected_loose_meters"] > loose_middle["expected_loose_meters"] > loose_last["expected_loose_meters"]
    # The set pair succeeds earliest as a pair when the loose piece is woven last.
    assert loose_last["set_probability"] > loose_first["set_probability"]
    assert loose_first["set_probability"] == pytest.approx(loose_first["clean_through_probability"][-1])
    assert loose_last["set_probability"] == pytest.approx(loose_last["clean_through_probability"][1])


def test_evaluation_matches_monte_carlo():
    reed = make_reed(shape=1.8, scale=240.0, age=70.0)
    pieces = make_pieces(loose_len=45.0, set_len=60.0)
    rng = np.random.default_rng(20261207)
    lifetimes = reed.scale_m * rng.weibull(reed.shape, size=400_000)
    survivors = lifetimes[lifetimes > reed.age_m]
    remaining = survivors - reed.age_m

    first = evaluate_order(reed, pieces, ["L", "A", "B"])
    loose_cap = 45.0
    assert np.mean(np.minimum(remaining, loose_cap)) == pytest.approx(first["expected_loose_meters"], abs=0.02)
    assert np.mean(remaining > 165.0) == pytest.approx(first["set_probability"], abs=0.01)

    last = evaluate_order(reed, pieces, ["A", "B", "L"])
    assert np.mean(remaining > 120.0) == pytest.approx(last["set_probability"], abs=0.01)
    # With loose last, its meters only count before a burr inside the loose piece.
    assert np.mean(np.minimum(np.maximum(remaining - 120.0, 0.0), 45.0)) == pytest.approx(
        last["expected_loose_meters"], abs=0.02)


def test_recommend_endpoints_pick_pure_strategies():
    results = evaluate_orders(make_reed(), make_pieces())
    loose_favored = recommend(results, set_weight=0.0)
    set_favored = recommend(results, set_weight=1.0)
    assert loose_favored["order"] == ["L", "A", "B"]
    assert set_favored["order"] == ["A", "B", "L"]
    with pytest.raises(ValueError):
        recommend(results, set_weight=1.5)


def test_reconcile_loose_first_with_concurrently_mounted_set_piece():
    pieces = make_pieces(loose_len=50.0, set_len=40.0)
    report = reconcile_inspection(
        pieces, ["L", "A", "B"],
        InspectionRecord(piece_id="L", burr_found=True, first_burr_meter_m=30.0),
        StartLog(started_piece_ids=["L", "A"]), make_reed(),
    )
    states = {row["id"]: row for row in report["pieces"]}
    assert states["L"]["state"] == PARTIAL and states["L"]["accepted_meters_m"] == 30.0
    assert states["A"]["state"] == BURR and states["A"]["accepted_meters_m"] == 0.0
    assert states["B"]["state"] == CANCELLED and states["B"]["accepted_meters_m"] == 0.0
    assert report["retained_start_ids"] == ["L", "A"]
    assert report["flagged_start_ids"] == ["A"]
    assert report["cancelled_piece_ids"] == ["B"]
    assert report["complete_sets"] == 0
    assert report["loose_meters_accepted"] == 30.0
    assert report["accepted_meters_total"] == 30.0
    assert report["first_burr_offset_m"] == 30.0
    assert report["first_burr_reed_meter_m"] == 90.0
    assert "started_after_burr:A" in report["conflicts"]


def test_reconcile_set_pair_finished_before_loose_piece_burr():
    pieces = make_pieces(loose_len=50.0, set_len=40.0)
    report = reconcile_inspection(
        pieces, ["A", "B", "L"],
        InspectionRecord(piece_id="L", burr_found=True, first_burr_meter_m=5.0),
        StartLog(started_piece_ids=["A", "B", "L"]), make_reed(),
    )
    states = {row["id"]: row for row in report["pieces"]}
    assert states["A"]["state"] == CLEAN and states["B"]["state"] == CLEAN
    assert states["L"]["state"] == PARTIAL and states["L"]["accepted_meters_m"] == 5.0
    assert report["complete_sets"] == 1
    assert report["set_meters_accepted"] == 80.0
    assert report["accepted_meters_total"] == 85.0
    assert report["conflicts"] == []
    assert report["flagged_start_ids"] == []
    assert report["first_burr_offset_m"] == 85.0


def test_reconcile_burr_on_set_piece_breaks_the_set():
    pieces = make_pieces()
    report = reconcile_inspection(
        pieces, ["A", "L", "B"],
        InspectionRecord(piece_id="L", burr_found=True, first_burr_meter_m=20.0),
        StartLog(started_piece_ids=["A", "L"]),
    )
    states = {row["id"]: row for row in report["pieces"]}
    assert states["A"]["state"] == CLEAN and states["A"]["accepted_meters_m"] == 0.0
    assert states["L"]["state"] == PARTIAL and states["L"]["accepted_meters_m"] == 20.0
    assert states["B"]["state"] == CANCELLED
    assert report["complete_sets"] == 0
    assert report["accepted_meters_total"] == 20.0


def test_reconcile_clean_inspection_keeps_started_prefix_pending():
    pieces = make_pieces()
    report = reconcile_inspection(
        pieces, ["L", "A", "B"],
        InspectionRecord(piece_id="A", burr_found=False),
        StartLog(started_piece_ids=["L", "A"]),
    )
    states = {row["id"]: row for row in report["pieces"]}
    assert states["L"]["state"] == CLEAN and states["L"]["accepted_meters_m"] == 50.0
    assert states["A"]["state"] == CLEAN and states["A"]["accepted_meters_m"] == 0.0
    assert states["B"]["state"] == PENDING and states["B"]["accepted_meters_m"] == 0.0
    assert report["complete_sets"] == 0
    assert report["first_burr_offset_m"] is None


def test_reconcile_rejects_invalid_logs():
    pieces = make_pieces()
    with pytest.raises(ValueError, match="mounted prefix"):
        reconcile_inspection(pieces, ["L", "A", "B"],
                             InspectionRecord(piece_id="L", first_burr_meter_m=10.0),
                             StartLog(started_piece_ids=["A"]))
    with pytest.raises(ValueError, match="no retained start record"):
        reconcile_inspection(pieces, ["L", "A", "B"],
                             InspectionRecord(piece_id="B", first_burr_meter_m=10.0),
                             StartLog(started_piece_ids=["L"]))
    with pytest.raises(ValueError, match="cannot exceed"):
        reconcile_inspection(pieces, ["L", "A", "B"],
                             InspectionRecord(piece_id="L", first_burr_meter_m=99.0),
                             StartLog(started_piece_ids=["L"]))
    with pytest.raises(ValueError, match="burr meter"):
        reconcile_inspection(pieces, ["L", "A", "B"],
                             InspectionRecord(piece_id="L", burr_found=False, first_burr_meter_m=10.0),
                             StartLog(started_piece_ids=["L"]))
