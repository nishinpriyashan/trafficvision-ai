"""Unit tests for virtual counting line crossing detection."""

from core.line_crossing import CountingLineConfig, LineCrossingDetector


def test_horizontal_a_to_b_and_b_to_a() -> None:
    cfg = CountingLineConfig(orientation="horizontal", position_ratio=0.5)
    detector = LineCrossingDetector(cfg, frame_width=1000, frame_height=600)
    assert detector.line_coord == 300

    # Vehicle 1 moves top -> bottom (A_to_B)
    assert detector.check_crossing(1, None, (100, 280)) is None
    assert detector.check_crossing(1, (100, 280), (100, 320)) == "A_to_B"

    # Vehicle 2 moves bottom -> top (B_to_A)
    assert detector.check_crossing(2, None, (200, 330)) is None
    assert detector.check_crossing(2, (200, 330), (200, 270)) == "B_to_A"


def test_vertical_crossing() -> None:
    cfg = CountingLineConfig(orientation="vertical", position_ratio=0.5)
    detector = LineCrossingDetector(cfg, frame_width=800, frame_height=600)
    assert detector.line_coord == 400

    # Left -> Right (A_to_B)
    assert detector.check_crossing(10, None, (380, 300)) is None
    assert detector.check_crossing(10, (380, 300), (420, 300)) == "A_to_B"

    # Right -> Left (B_to_A)
    assert detector.check_crossing(11, None, (430, 300)) is None
    assert detector.check_crossing(11, (430, 300), (390, 300)) == "B_to_A"


def test_no_duplicate_count_when_oscillating_near_line() -> None:
    cfg = CountingLineConfig(orientation="horizontal", position_ratio=0.5)
    detector = LineCrossingDetector(cfg, frame_width=1000, frame_height=600)

    # Crosses A -> B once
    assert detector.check_crossing(5, (100, 290), (100, 310)) == "A_to_B"
    # Jitters on/across the line back and forth
    assert detector.check_crossing(5, (100, 310), (100, 300)) is None
    assert detector.check_crossing(5, (100, 300), (100, 295)) == "B_to_A"
    # Crosses A -> B again: must NOT be counted again in A_to_B
    assert detector.check_crossing(5, (100, 295), (100, 315)) is None
    # Crosses B -> A again: must NOT be counted again in B_to_A
    assert detector.check_crossing(5, (100, 315), (100, 285)) is None


def test_exact_on_line_transition() -> None:
    cfg = CountingLineConfig(orientation="horizontal", position_ratio=0.5)
    detector = LineCrossingDetector(cfg, frame_width=1000, frame_height=600)

    assert detector.check_crossing(7, None, (100, 290)) is None
    # Lands exactly on line_coord (300)
    assert detector.check_crossing(7, (100, 290), (100, 300)) is None
    # Continues to 310 -> should still detect A_to_B
    assert detector.check_crossing(7, (100, 300), (100, 310)) == "A_to_B"
