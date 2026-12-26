"""Comprehensive unit and end-to-end tests for png2svg-cad-agent."""

from __future__ import annotations

import math
import zipfile
from pathlib import Path

import numpy as np
import pytest

from png2svg_cad import preprocess as prep_mod
from png2svg_cad.cli import main as cli_main
from png2svg_cad.ocr import ExternalJsonOcrAdapter
from png2svg_cad.pipeline import vectorize_array
from png2svg_cad.preprocess import load_image, preprocess_image
from png2svg_cad.primitives import (
    fit_circle_kasa,
    merge_collinear_lines,
    reconstruct_dashed_lines,
    zhang_suen_thin,
)
from png2svg_cad.schema import (
    LinePrimitive,
    TextPrimitive,
    VectorDocument,
    arc_from_center,
    normalize_rebar_text,
    svg_arc_to_center,
    to_svg,
)
from png2svg_cad.synthetic import build_arch_floorplan, build_struct_framing
from png2svg_cad.validator import (
    evaluate_against_reference,
    evaluate_rasters,
    parse_svg_to_doc,
    rasterize_doc,
    validate_svg,
)


def test_normalize_rebar_text_equivalence() -> None:
    assert normalize_rebar_text("6Φ25") == "6B25"
    assert normalize_rebar_text("6φ25") == "6B25"
    assert normalize_rebar_text("６Ｂ２５") == "6B25"
    assert normalize_rebar_text("6b25") == "6B25"
    assert normalize_rebar_text("KL1(2) 250×600") == normalize_rebar_text("KL1(2) 250x600")


def test_arc_roundtrip_geometry() -> None:
    arc = arc_from_center(100.0, 200.0, 70.0, 270.0, 360.0, sweep=1, semantic_name="single_leaf_door")
    res = svg_arc_to_center(arc.x1, arc.y1, arc.r, arc.r, arc.large_arc, arc.sweep, arc.x2, arc.y2)
    assert res is not None
    cx, cy, r, sd, ed, span = res
    assert abs(cx - 100.0) < 0.01
    assert abs(cy - 200.0) < 0.01
    assert abs(r - 70.0) < 0.01
    assert abs(span - 90.0) < 0.01
    assert abs(sd - 270.0) < 0.05
    assert abs(ed - 0.0) < 0.05


def test_schema_validator_catches_zero_score_violations() -> None:
    doc = VectorDocument(
        width=400,
        height=300,
        lines=[LinePrimitive(10, 10, 100, 10, semantic_name="wall")],
        arcs=[arc_from_center(100, 100, 40, 0, 90, sweep=1, semantic_name="single_leaf_door")],
        texts=[TextPrimitive("KL1", 50, 200, font_size=20, angle_deg=-90)],
    )
    svg = to_svg(doc)
    rep = validate_svg(svg, expected_size=(400, 300))
    assert rep.valid
    assert not rep.fatal_errors
    assert not rep.warnings
    assert rep.line_count == 1 and rep.arc_count == 1 and rep.text_count == 1

    # Size mismatch -> invalid.
    rep_bad_sz = validate_svg(svg, expected_size=(401, 300))
    assert not rep_bad_sz.valid

    # Missing SVG namespace -> invalid.
    no_ns = svg.replace(' xmlns="http://www.w3.org/2000/svg"', "")
    assert not validate_svg(no_ns).valid

    # Embedded image -> invalid.
    with_img = svg.replace("</svg>", '<image href="x.png" width="10" height="10"/></svg>')
    assert not validate_svg(with_img).valid

    # Transform on <g> and style transform on <text> -> warnings.
    warn_svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100" viewBox="0 0 100 100">'
        '<g transform="translate(5,5)"><line x1="0" y1="0" x2="10" y2="10"/></g>'
        '<text x="10" y="20" style="transform: rotate(30deg)">A</text>'
        "</svg>"
    )
    rep_w = validate_svg(warn_svg, expected_size=(100, 100))
    assert len(rep_w.warnings) >= 2


def test_parse_svg_ignores_transformed_group_and_style_transform_text() -> None:
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="200" height="200" viewBox="0 0 200 200">'
        '<g transform="translate(10,10)"><line x1="0" y1="0" x2="50" y2="0"/></g>'
        '<line x1="10" y1="20" x2="90" y2="20" data-semantic-name="wall"/>'
        '<text x="10" y="60" style="transform: rotate(45deg)">DROP</text>'
        '<text x="10" y="80" transform="rotate(-90 10 80)">KEEP</text>'
        "</svg>"
    )
    doc = parse_svg_to_doc(svg)
    assert len(doc.lines) == 1
    assert doc.lines[0].semantic_name == "wall"
    assert len(doc.texts) == 1
    assert doc.texts[0].text == "KEEP"
    assert abs(doc.texts[0].angle_deg + 90.0) < 0.01


def test_kasa_circle_fit_and_dash_reconstruction() -> None:
    angs = np.linspace(0, 2 * math.pi, 60, endpoint=False)
    pts = np.column_stack([120.0 + 25.0 * np.cos(angs), 80.0 + 25.0 * np.sin(angs)])
    fit = fit_circle_kasa(pts)
    assert fit is not None
    cx, cy, r, rmse = fit
    assert abs(cx - 120.0) < 0.05 and abs(cy - 80.0) < 0.05 and abs(r - 25.0) < 0.05
    assert rmse < 0.05

    # Periodic dash-dot sequence should collapse into one dashed line.
    segs = []
    x = 50.0
    for _ in range(8):
        segs.append(LinePrimitive(x, 100.0, x + 22.0, 100.0, stroke_width=1.5))
        segs.append(LinePrimitive(x + 30.0, 100.0, x + 34.0, 100.0, stroke_width=1.5))
        x += 42.0
    out = reconstruct_dashed_lines(segs)
    assert len(out) == 1
    assert out[0].is_dashed and out[0].dash_pattern is not None
    assert out[0].length > 320.0

    # Collinear solid segments merge into one line.
    col = [
        LinePrimitive(10, 50, 80, 50.4),
        LinePrimitive(81, 49.8, 160, 50.1),
        LinePrimitive(161, 50.0, 220, 50.0),
    ]
    merged = merge_collinear_lines(col)
    assert len(merged) == 1
    assert abs(merged[0].length - 210.0) < 2.0


def test_pure_numpy_preprocess_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure preprocessing & thinning work with zero OpenCV/SciPy installed."""
    monkeypatch.setattr(prep_mod, "_HAS_CV2", False)
    monkeypatch.setattr(prep_mod, "_HAS_SCIPY", False)

    img = np.full((120, 160), 255, dtype=np.uint8)
    img[20:25, 20:140] = 0
    img[60:90, 60:90] = 0
    prep = preprocess_image(img, mask_text=False)
    assert prep.binary.any()
    assert prep.solid_fill_mask.any()
    skel = zhang_suen_thin(prep.linework_mask)
    assert skel.any()


def test_end_to_end_arch_and_struct_and_dark_cad() -> None:
    cases = [
        build_arch_floorplan("001", dark_mode=False, color_layers=False),
        build_struct_framing("002"),
        build_arch_floorplan("003", dark_mode=True, color_layers=True, noise_sigma=1.5, vignette=0.15),
    ]
    for case in cases:
        rgb = case.png_array
        gray = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]).astype(np.uint8)
        res = vectorize_array(gray, rgb)
        assert res.validation.valid, res.validation.fatal_errors
        assert not res.validation.warnings
        assert len(res.doc.circles) == len(case.ref_doc.circles)
        for rc in case.ref_doc.circles:
            assert any(
                abs(pc.cx - rc.cx) <= 3.5 and abs(pc.cy - rc.cy) <= 3.5 and abs(pc.r - rc.r) <= 3.5
                for pc in res.doc.circles
            ), f"Missing bubble circle ({rc.cx}, {rc.cy}, r={rc.r}) in {case.case_id}"

        proxy = evaluate_against_reference(res.doc, case.ref_doc, tolerance_px=4.0)
        assert proxy.primitive_f1 >= 0.96
        assert proxy.semantic_macro_f1 >= 0.93
        assert proxy.render_f1 >= 0.94
        assert proxy.total_score >= 85.0

        rm = evaluate_rasters(rasterize_doc(res.doc), rasterize_doc(case.ref_doc), tolerance_px=4.0)
        assert rm.chamfer_px <= 1.2


def test_rebar_text_matching_with_external_ocr_json(tmp_path: Path) -> None:
    case = build_struct_framing("002")
    ocr_file = tmp_path / "ocr.json"
    entries = [
        {
            "text": t.text.replace("6Φ25", "6B25"),
            "x": t.x,
            "y": t.y,
            "font_size": t.font_size,
            "angle_deg": t.angle_deg,
            "anchor": t.anchor,
        }
        for t in case.ref_doc.texts
    ]
    import json

    ocr_file.write_text(json.dumps(entries, ensure_ascii=False), encoding="utf-8")
    rgb = case.png_array
    gray = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]).astype(np.uint8)
    res = vectorize_array(gray, rgb, ocr_adapter=ExternalJsonOcrAdapter(ocr_file))
    proxy = evaluate_against_reference(res.doc, case.ref_doc, tolerance_px=4.0)
    assert proxy.text_f1 == pytest.approx(1.0)
    assert proxy.total_score >= 95.0


def test_cli_batch_creates_flat_root_tianchi_zip(tmp_path: Path) -> None:
    from PIL import Image

    in_dir = tmp_path / "dataset"
    case = build_arch_floorplan("001")
    d1 = in_dir / "001" / "input"
    d1.mkdir(parents=True)
    Image.fromarray(case.png_array).save(d1 / "drawing.png")
    (in_dir / "001" / "instruction.md").write_text(case.instruction_md, encoding="utf-8")

    # Also test flat layout entry.
    Image.fromarray(case.png_array).save(in_dir / "002.png")

    out_dir = tmp_path / "svgs"
    zip_path = tmp_path / "submission.zip"
    rc = cli_main(["batch", "--in-dir", str(in_dir), "--out-dir", str(out_dir), "--zip", str(zip_path)])
    assert rc == 0
    assert zip_path.exists()

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = sorted(zf.namelist())
        assert names == ["001.svg", "002.svg"]
        for name in names:
            assert "/" not in name
            svg_text = zf.read(name).decode("utf-8")
            rep = validate_svg(svg_text, expected_size=(case.ref_doc.width, case.ref_doc.height))
            assert rep.valid
            assert not rep.warnings
            assert rep.width == 1600 and rep.height == 1100

    # Smoke test CLI validate and eval commands.
    ref_path = tmp_path / "ref.svg"
    ref_path.write_text(to_svg(case.ref_doc), encoding="utf-8")
    assert cli_main(["validate", "--svg", str(out_dir / "001.svg"), "--png", str(d1 / "drawing.png")]) == 0
    assert cli_main(["eval", "--pred", str(out_dir / "001.svg"), "--ref", str(ref_path)]) == 0
    gray, _ = load_image(str(d1 / "drawing.png"))
    assert gray.shape == (1100, 1600)
