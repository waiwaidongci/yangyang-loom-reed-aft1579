"""Demonstrate the three-piece loose/set weave-order readout and late inspection back-calculation.

Run from backend/ with:  python -m scripts.demo_weaving
The numbers are deterministic; the Weibull curve stands in for an approved
reed lifetime model expressed in woven meters.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.domain.weaving import (
    InspectionRecord,
    Piece,
    ReedLife,
    StartLog,
    evaluate_orders,
    reconcile_inspection,
    recommend,
)


def main():
    pieces = [
        Piece(id="loose-1", kind="loose", length_m=60.0),
        Piece(id="set-a", kind="set", length_m=50.0),
        Piece(id="set-b", kind="set", length_m=50.0),
    ]
    # Reed already aged 140 m; approved Weibull curve S(t)=exp(-(t/260)^2.1).
    reed = ReedLife(shape=2.1, scale_m=260.0, age_m=140.0)

    print("=== 按当前筘龄排织序：三匹同速连织，定长 60/50/50 米 ===")
    evaluations = evaluate_orders(reed, pieces)
    for result in evaluations:
        print(json.dumps(result, ensure_ascii=False))

    print("\n=== 取舍：散布优先 / 平衡 / 成套优先 ===")
    for label, weight in (("散布优先", 0.0), ("平衡", 0.5), ("成套优先", 1.0)):
        choice = recommend(evaluations, set_weight=weight)
        print(label, json.dumps(choice, ensure_ascii=False))

    print("\n=== 晚到验布记录一：散布先织，第二匹已并发上机后才知有刺 ===")
    late_burr = reconcile_inspection(
        pieces,
        ["loose-1", "set-a", "set-b"],
        InspectionRecord(piece_id="loose-1", burr_found=True, first_burr_meter_m=42.0),
        StartLog(started_piece_ids=["loose-1", "set-a"]),
        reed,
    )
    print(json.dumps(late_burr, ensure_ascii=False, indent=2))

    print("\n=== 晚到验布记录二：套布先成套织完，散布开织 8 米见刺 ===")
    set_first = reconcile_inspection(
        pieces,
        ["set-a", "set-b", "loose-1"],
        InspectionRecord(piece_id="loose-1", burr_found=True, first_burr_meter_m=8.0),
        StartLog(started_piece_ids=["set-a", "set-b", "loose-1"]),
        reed,
    )
    print(json.dumps(set_first, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
