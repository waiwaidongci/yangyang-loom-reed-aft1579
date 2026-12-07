"""Three fixed-length pieces on one reed: loose cloth vs. two-piece set trade-off.

One reed weaves three pieces at the same beat-up speed (一片筘同速连织三匹定长布).
The loose piece (散布) is accepted on the burr-free meters already woven before
the first burr; the two set pieces (套布) are accepted only as a pair when both
finish burr-free.  The approved reed lifetime curve is a Weibull survival model
parameterized in meters of cloth.

Late inspection records are back-calculated from the meter of the first burr
mark.  Inspection runs concurrently with mounting the next piece: pieces already
mounted keep their start record, while every remaining piece is held once a burr
becomes known (验布与下一匹上机并发，先上机的保留开织记录，已知有刺就停开余匹).
"""

from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from scipy.integrate import quad

LOOSE = "loose"
SET = "set"
PIECE_KINDS = (LOOSE, SET)

# Piece-level reconciliation states.
CLEAN = "completed_clean"
PARTIAL = "accepted_partial"
BURR = "burr_affected"
CANCELLED = "cancelled"
PENDING = "pending"


class Piece(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False, strict=True)
    id: str = Field(min_length=1, max_length=48, pattern=r"^[A-Za-z0-9._-]+$")
    kind: Literal[LOOSE, SET]
    length_m: float = Field(gt=0, le=100000)


class ReedLife(BaseModel):
    """Weibull lifetime curve S(t) = exp(-(t / scale_m) ** shape)."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)
    shape: float = Field(gt=0, le=10)
    scale_m: float = Field(gt=0, le=1_000_000)
    age_m: float = Field(ge=0, le=1_000_000)


class InspectionRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False, strict=True)
    piece_id: str = Field(min_length=1, max_length=48)
    burr_found: bool = True
    first_burr_meter_m: float | None = Field(default=None, gt=0, le=100000)


class StartLog(BaseModel):
    """Mounting records in the order pieces went onto the loom."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False, strict=True)
    started_piece_ids: list[str] = Field(min_length=1, max_length=3)


def validate_pieces(pieces: list[Piece]) -> list[Piece]:
    if len(pieces) != 3:
        raise ValueError("Exactly three fixed-length pieces are woven on the reed.")
    ids = [piece.id for piece in pieces]
    if len(set(ids)) != 3:
        raise ValueError("Piece ids must be unique.")
    kinds = sorted(piece.kind for piece in pieces)
    if kinds != [LOOSE, SET, SET]:
        raise ValueError("Exactly one loose piece and two set pieces are required.")
    return pieces


def _survival(reed: ReedLife, meter: float) -> float:
    return float(np.exp(-((meter / reed.scale_m) ** reed.shape)))


def conditional_survival(reed: ReedLife, meters_ahead: float) -> float:
    """Probability of staying burr-free for `meters_ahead` more woven meters."""
    base = (reed.age_m / reed.scale_m) ** reed.shape
    ahead = ((reed.age_m + meters_ahead) / reed.scale_m) ** reed.shape
    return float(np.exp(-(ahead - base)))


def _expected_loose_meters(reed: ReedLife, start_offset_m: float, end_offset_m: float) -> float:
    """E[loose meters] between the piece's own start and end offsets on the reed."""
    value, _ = quad(lambda x: conditional_survival(reed, x), start_offset_m, end_offset_m,
                    epsabs=1e-10, epsrel=1e-10, limit=200)
    return float(value)


def canonical_orders(pieces: list[Piece]) -> list[list[str]]:
    """The three distinct orders: the exchangeable set pieces sit in id order."""
    validate_pieces(pieces)
    loose_id = next(piece.id for piece in pieces if piece.kind == LOOSE)
    set_ids = sorted(piece.id for piece in pieces if piece.kind == SET)
    set_a, set_b = set_ids
    return [
        [loose_id, set_a, set_b],
        [set_a, loose_id, set_b],
        [set_a, set_b, loose_id],
    ]


def evaluate_order(reed: ReedLife, pieces: list[Piece], order_ids: list[str]) -> dict:
    validate_pieces(pieces)
    by_id = {piece.id: piece for piece in pieces}
    if sorted(order_ids) != sorted(by_id) or len(set(order_ids)) != 3:
        raise ValueError("The weave order must be a permutation of the three pieces.")
    ordered = [by_id[piece_id] for piece_id in order_ids]

    boundaries = np.cumsum([piece.length_m for piece in ordered]).tolist()
    clean_through = [conditional_survival(reed, boundary) for boundary in boundaries]
    burr_in_piece = [1.0 - clean_through[0]]
    burr_in_piece += [clean_through[j - 1] - clean_through[j] for j in range(1, 3)]

    loose_position = next(i for i, piece in enumerate(ordered, start=1) if piece.kind == LOOSE)
    loose = ordered[loose_position - 1]
    loose_start = 0.0 if loose_position == 1 else boundaries[loose_position - 2]
    loose_end = boundaries[loose_position - 1]
    expected_loose = _expected_loose_meters(reed, loose_start, loose_end)

    set_positions = [i for i, piece in enumerate(ordered, start=1) if piece.kind == SET]
    set_end_position = max(set_positions)
    set_probability = clean_through[set_end_position - 1]
    set_total_meters = sum(piece.length_m for piece in piece_and_kind(ordered, SET))

    return {
        "order": list(order_ids),
        "loose_position": loose_position,
        "boundaries_m": [round(boundary, 6) for boundary in boundaries],
        "piece_burr_probability": [round(probability, 6) for probability in burr_in_piece],
        "clean_through_probability": [round(probability, 6) for probability in clean_through],
        "loose_length_m": loose.length_m,
        "expected_loose_meters": round(expected_loose, 6),
        "loose_recovery_ratio": round(expected_loose / loose.length_m, 6),
        "set_probability": round(set_probability, 6),
        "expected_complete_sets": round(set_probability, 6),
        "set_total_meters": set_total_meters,
        "expected_set_meters": round(set_total_meters * set_probability, 6),
        "expected_accepted_meters": round(expected_loose + set_total_meters * set_probability, 6),
    }


def piece_and_kind(ordered, kind):
    return [piece for piece in ordered if piece.kind == kind]


def evaluate_orders(reed: ReedLife, pieces: list[Piece]) -> list[dict]:
    """Readout for every distinct weave order under the current reed age."""
    return [evaluate_order(reed, pieces, order_ids) for order_ids in canonical_orders(pieces)]


def recommend(evaluations: list[dict], set_weight: float) -> dict:
    """Pick an order from a weighted score; set_weight=1 favors sets, 0 favors loose cloth."""
    if not 0.0 <= set_weight <= 1.0:
        raise ValueError("set_weight must lie within [0, 1].")
    scored = []
    for evaluation in evaluations:
        score = (
            set_weight * evaluation["set_probability"]
            + (1.0 - set_weight) * evaluation["loose_recovery_ratio"]
        )
        scored.append((score, evaluation))
    score, best = sorted(scored, key=lambda item: (-item[0], item[1]["loose_position"], item[1]["order"]))[0]
    return {
        "set_weight": set_weight,
        "order": best["order"],
        "loose_position": best["loose_position"],
        "score": round(score, 6),
        "expected_loose_meters": best["expected_loose_meters"],
        "set_probability": best["set_probability"],
    }


def reconcile_inspection(
    pieces: list[Piece],
    order_ids: list[str],
    inspection: InspectionRecord,
    start_log: StartLog,
    reed: ReedLife | None = None,
) -> dict:
    """Back-calculate receipts from a late inspection record and the start log.

    Returns per-piece states and accepted meters under the rules:
    loose cloth is accepted up to the first burr mark; the set pair counts only
    when both set pieces finished before the burr; mounted pieces keep their
    start record and unstarted pieces behind the burr are cancelled.
    """
    validate_pieces(pieces)
    by_id = {piece.id: piece for piece in pieces}
    if sorted(order_ids) != sorted(by_id) or len(set(order_ids)) != 3:
        raise ValueError("The weave order must be a permutation of the three pieces.")
    started = start_log.started_piece_ids
    if any(piece_id not in by_id for piece_id in started) or len(set(started)) != len(started):
        raise ValueError("The start log references unknown or duplicated piece ids.")
    if started != order_ids[: len(started)]:
        raise ValueError("Start records must follow the weave order as a mounted prefix.")
    if inspection.piece_id not in by_id:
        raise ValueError("The inspection record references an unknown piece id.")
    inspected_index = order_ids.index(inspection.piece_id)
    if inspected_index >= len(started):
        raise ValueError("The inspected piece has no retained start record.")

    inspected_piece = by_id[inspection.piece_id]
    if inspection.burr_found:
        if inspection.first_burr_meter_m is None:
            raise ValueError("first_burr_meter_m is required when a burr was found.")
        if inspection.first_burr_meter_m > inspected_piece.length_m:
            raise ValueError("The first burr meter cannot exceed the inspected piece length.")
    elif inspection.first_burr_meter_m is not None:
        raise ValueError("Do not report a burr meter when no burr was found.")

    prefix_lengths = np.cumsum([0.0] + [by_id[piece_id].length_m for piece_id in order_ids]).tolist()
    first_burr_offset_m = None
    first_burr_reed_meter_m = None
    if inspection.burr_found:
        first_burr_offset_m = prefix_lengths[inspected_index] + inspection.first_burr_meter_m
        if reed is not None:
            first_burr_reed_meter_m = reed.age_m + first_burr_offset_m

    conflicts: list[str] = []
    flagged_start_ids: list[str] = []
    cancelled_ids: list[str] = []
    piece_results = []
    for position, piece_id in enumerate(order_ids, start=1):
        index = position - 1
        piece = by_id[piece_id]
        is_started = index < len(started)
        if not inspection.burr_found:
            state = CLEAN if is_started else PENDING
            accepted = piece.length_m if is_started else 0.0
        elif index < inspected_index:
            state = CLEAN
            accepted = piece.length_m
        elif index == inspected_index:
            if piece.kind == LOOSE:
                state = PARTIAL
                accepted = inspection.first_burr_meter_m
            else:
                state = BURR
                accepted = 0.0
        else:
            if is_started:
                # Mounted concurrently before the burr was known: keep the record, flag the cloth.
                state = BURR
                accepted = 0.0
                flagged_start_ids.append(piece_id)
                conflicts.append(f"started_after_burr:{piece_id}")
            else:
                state = CANCELLED
                accepted = 0.0
                cancelled_ids.append(piece_id)
        piece_results.append({
            "id": piece_id, "kind": piece.kind, "position": position,
            "length_m": piece.length_m, "state": state,
            "started": is_started, "accepted_meters_m": round(float(accepted), 6),
        })

    set_rows = [row for row in piece_results if row["kind"] == SET]
    set_completed = all(row["state"] == CLEAN for row in set_rows)
    if not set_completed and inspection.burr_found:
        conflicts.append("set_pair_incomplete")
    for row in set_rows:
        if set_completed:
            row["accepted_meters_m"] = row["length_m"]
        else:
            row["accepted_meters_m"] = 0.0

    loose_row = next(row for row in piece_results if row["kind"] == LOOSE)
    loose_meters = loose_row["accepted_meters_m"]
    set_meters = sum(row["accepted_meters_m"] for row in set_rows)
    return {
        "order": list(order_ids),
        "inspected_piece_id": inspection.piece_id,
        "burr_found": inspection.burr_found,
        "first_burr_offset_m": round(first_burr_offset_m, 6) if first_burr_offset_m is not None else None,
        "first_burr_reed_meter_m": round(first_burr_reed_meter_m, 6) if first_burr_reed_meter_m is not None else None,
        "retained_start_ids": list(started),
        "flagged_start_ids": flagged_start_ids,
        "cancelled_piece_ids": cancelled_ids,
        "pieces": piece_results,
        "loose_meters_accepted": round(float(loose_meters), 6),
        "complete_sets": 1 if set_completed else 0,
        "set_meters_accepted": round(float(set_meters), 6),
        "accepted_meters_total": round(float(loose_meters + set_meters), 6),
        "conflicts": conflicts,
    }
