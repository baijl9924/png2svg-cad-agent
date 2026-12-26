"""Command-line interface for png2svg-cad-agent."""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .ocr import ExternalJsonOcrAdapter
from .pipeline import PipelineConfig, vectorize_array, vectorize_file
from .preprocess import load_image, preprocess_image
from .preview import build_preview_html
from .primitives import naive_contour_baseline
from .schema import VectorDocument
from .synthetic import generate_synthetic_suite
from .validator import (
    evaluate_against_reference,
    evaluate_rasters,
    parse_svg_to_doc,
    rasterize_doc,
    validate_svg,
)


def _discover_inputs(in_dir: Path) -> List[Tuple[str, Path, Optional[Path]]]:
    """Support both Tianchi nested (001/input/drawing.png) and flat (001.png) directory layouts."""
    items: List[Tuple[str, Path, Optional[Path]]] = []
    for child in sorted(in_dir.iterdir()):
        if child.is_dir():
            nested = child / "input" / "drawing.png"
            if nested.exists():
                instr = child / "instruction.md"
                items.append((child.name, nested, instr if instr.exists() else None))
        elif child.suffix.lower() == ".png":
            items.append((child.stem, child, None))
    return items


def _cmd_run(args: argparse.Namespace) -> int:
    cfg = PipelineConfig(
        rdp_epsilon=args.rdp_epsilon,
        snap_radius=args.snap_radius,
        reconstruct_dashes=not args.no_dashes,
        mask_text=not args.no_text_mask,
        include_layer_groups=not args.flat,
        colorize=args.colorize,
    )
    res = vectorize_file(
        args.input,
        args.output,
        config=cfg,
        instruction_path=args.instruction,
        ocr_json=args.ocr_json,
    )
    summary = {
        "output": str(args.output),
        "width": res.doc.width,
        "height": res.doc.height,
        "primitives": res.doc.primitive_count,
        "lines": len(res.doc.lines),
        "arcs": len(res.doc.arcs),
        "circles": len(res.doc.circles),
        "texts": len(res.doc.texts),
        "ocr_backend": res.ocr_backend,
        "semantic_counts": res.semantic_counts,
        "elapsed_sec": round(res.elapsed_sec, 3),
        "valid": res.validation.valid,
        "fatal_errors": res.validation.fatal_errors,
        "warnings_count": len(res.validation.warnings),
        "self_tol_f1": round(res.self_metrics.tol_coverage_f1, 4),
        "self_chamfer_px": round(res.self_metrics.chamfer_px, 3),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if res.validation.valid else 2


def _cmd_batch(args: argparse.Namespace) -> int:
    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ocr_dir = Path(args.ocr_dir) if args.ocr_dir else None

    entries = _discover_inputs(in_dir)
    if not entries:
        print(f"No drawings found under {in_dir}", file=sys.stderr)
        return 1

    cfg = PipelineConfig(
        include_layer_groups=not args.flat,
        reconstruct_dashes=not args.no_dashes,
        mask_text=not args.no_text_mask,
    )
    written: List[Tuple[str, Path]] = []
    ok_all = True
    for case_id, png_path, instr_path in entries:
        ocr_json = None
        if ocr_dir is not None:
            cand = ocr_dir / f"{case_id}.json"
            if cand.exists():
                ocr_json = cand
        out_svg = out_dir / f"{case_id}.svg"
        res = vectorize_file(
            png_path,
            out_svg,
            config=cfg,
            instruction_path=instr_path,
            ocr_json=ocr_json,
        )
        ok_all = ok_all and res.validation.valid
        written.append((case_id, out_svg))
        print(
            f"[{case_id}] primitives={res.doc.primitive_count} "
            f"valid={res.validation.valid} tol_f1={res.self_metrics.tol_coverage_f1:.3f} "
            f"time={res.elapsed_sec:.2f}s"
        )

    if args.zip:
        zip_path = Path(args.zip)
        zip_path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for case_id, svg_path in written:
                # Tianchi 532537 requires flat root entries (001.svg..020.svg).
                zf.write(svg_path, arcname=f"{case_id}.svg")
        print(f"Wrote flat-root submission zip: {zip_path} ({len(written)} entries)")

    return 0 if ok_all else 2


def _cmd_validate(args: argparse.Namespace) -> int:
    expected_size = None
    if args.png:
        from PIL import Image

        with Image.open(args.png) as im:
            expected_size = im.size
    report = validate_svg(Path(args.svg), expected_size=expected_size)
    print(json.dumps(report.__dict__, ensure_ascii=False, indent=2))
    return 0 if report.valid else 2


def _cmd_eval(args: argparse.Namespace) -> int:
    pred_doc = parse_svg_to_doc(Path(args.pred).read_text(encoding="utf-8"))
    ref_doc = parse_svg_to_doc(Path(args.ref).read_text(encoding="utf-8"))
    score = evaluate_against_reference(pred_doc, ref_doc, tolerance_px=args.tolerance)
    payload: Dict[str, object] = {
        "total_score": round(score.total_score, 2),
        "primitive_f1": round(score.primitive_f1, 4),
        "semantic_macro_f1": round(score.semantic_macro_f1, 4),
        "render_f1": round(score.render_f1, 4),
        "text_f1": round(score.text_f1, 4),
        "per_class_f1": {k: round(v, 4) for k, v in score.per_class_f1.items()},
        "pred_primitive_count": score.pred_primitive_count,
        "ref_primitive_count": score.ref_primitive_count,
    }
    if args.png:
        gray, _ = load_image(args.png)
        prep = preprocess_image(gray, mask_text=True)
        pred_mask = rasterize_doc(pred_doc, stroke_scale=1.0)
        ref_mask = rasterize_doc(ref_doc, stroke_scale=1.0)
        rm = evaluate_rasters(pred_mask, ref_mask, tolerance_px=args.tolerance)
        payload["raster_iou"] = round(rm.iou, 4)
        payload["raster_dice_f1"] = round(rm.dice_f1, 4)
        payload["raster_chamfer_px"] = round(rm.chamfer_px, 3)
        payload["raster_hausdorff95_px"] = round(rm.hausdorff95_px, 3)
        payload["png_text_candidates"] = len(prep.text_candidates)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    cases = generate_synthetic_suite(out_dir / "cases")
    results_summary: List[Dict[str, object]] = []
    preview_items: List[Dict[str, object]] = []

    for case in cases:
        case_dir = out_dir / "cases" / case.case_id
        ocr_path = case_dir / "ocr_hint.json"
        gray, rgb = load_image(str(case_dir / "input" / "drawing.png"))

        # Run engine without OCR (pure geometry) and with OCR JSON adapter.
        ocr_adapter = ExternalJsonOcrAdapter(ocr_path) if args.with_ocr_hint else None
        res = vectorize_array(gray, rgb, ocr_adapter=ocr_adapter)
        (case_dir / "pred.svg").write_text(res.svg, encoding="utf-8")

        # Naive contour-tracing baseline comparison.
        prep = preprocess_image(gray, rgb, mask_text=True)
        base_lines = naive_contour_baseline(prep.binary & ~prep.text_mask)
        base_doc = VectorDocument(width=case.ref_doc.width, height=case.ref_doc.height, lines=base_lines)

        proxy = evaluate_against_reference(res.doc, case.ref_doc, tolerance_px=4.0)
        base_proxy = evaluate_against_reference(base_doc, case.ref_doc, tolerance_px=4.0)
        pred_mask = rasterize_doc(res.doc, stroke_scale=1.0)
        ref_mask = rasterize_doc(case.ref_doc, stroke_scale=1.0)
        rm = evaluate_rasters(pred_mask, ref_mask, tolerance_px=4.0)
        base_rm = evaluate_rasters(rasterize_doc(base_doc), ref_mask, tolerance_px=4.0)

        compression = len(base_lines) / max(1, res.doc.primitive_count)
        metrics = {
            "id": case.case_id,
            "title": case.title,
            "valid_schema": res.validation.valid,
            "total_score": round(proxy.total_score, 2),
            "primitive_f1": round(proxy.primitive_f1, 4),
            "semantic_macro_f1": round(proxy.semantic_macro_f1, 4),
            "render_f1": round(proxy.render_f1, 4),
            "text_f1": round(proxy.text_f1, 4),
            "per_class_f1": {k: round(v, 4) for k, v in proxy.per_class_f1.items()},
            "iou": round(rm.iou, 4),
            "dice_f1": round(rm.dice_f1, 4),
            "chamfer_px": round(rm.chamfer_px, 3),
            "hausdorff95_px": round(rm.hausdorff95_px, 3),
            "pred_primitives": res.doc.primitive_count,
            "ref_primitives": case.ref_doc.primitive_count,
            "baseline_primitives": len(base_lines),
            "compression_ratio": round(compression, 2),
            "baseline_total_score": round(base_proxy.total_score, 2),
            "baseline_chamfer_px": round(base_rm.chamfer_px, 3),
            "elapsed_sec": round(res.elapsed_sec, 3),
            "lines": len(res.doc.lines),
            "arcs": len(res.doc.arcs),
            "circles": len(res.doc.circles),
        }
        results_summary.append(metrics)
        preview_items.append(
            {
                "id": case.case_id,
                "title": case.title,
                "png_array": case.png_array,
                "pred_doc": res.doc,
                "ref_doc": case.ref_doc,
                "metrics": metrics,
            }
        )

    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(results_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.preview_html:
        build_preview_html(preview_items, args.preview_html)

    print(json.dumps(results_summary, ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="png2svg", description="Engineering drawing PNG -> SVG vectorization engine")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Vectorize a single PNG drawing to SVG")
    p_run.add_argument("--input", "-i", required=True)
    p_run.add_argument("--output", "-o", required=True)
    p_run.add_argument("--instruction", default=None)
    p_run.add_argument("--ocr-json", default=None)
    p_run.add_argument("--rdp-epsilon", type=float, default=1.6)
    p_run.add_argument("--snap-radius", type=float, default=3.5)
    p_run.add_argument("--no-dashes", action="store_true")
    p_run.add_argument("--no-text-mask", action="store_true")
    p_run.add_argument("--flat", action="store_true", help="Emit flat primitives without <g> layer groups")
    p_run.add_argument("--colorize", action="store_true", help="Colorize layers for visual debugging only")
    p_run.set_defaults(func=_cmd_run)

    p_batch = sub.add_parser("batch", help="Batch convert directory and optionally build flat-root Tianchi ZIP")
    p_batch.add_argument("--in-dir", required=True)
    p_batch.add_argument("--out-dir", required=True)
    p_batch.add_argument("--zip", default=None)
    p_batch.add_argument("--ocr-dir", default=None)
    p_batch.add_argument("--flat", action="store_true")
    p_batch.add_argument("--no-dashes", action="store_true")
    p_batch.add_argument("--no-text-mask", action="store_true")
    p_batch.set_defaults(func=_cmd_batch)

    p_val = sub.add_parser("validate", help="Validate SVG against Tianchi 532537 rules")
    p_val.add_argument("--svg", required=True)
    p_val.add_argument("--png", default=None)
    p_val.set_defaults(func=_cmd_validate)

    p_eval = sub.add_parser("eval", help="Evaluate predicted SVG against reference SVG")
    p_eval.add_argument("--pred", required=True)
    p_eval.add_argument("--ref", required=True)
    p_eval.add_argument("--png", default=None)
    p_eval.add_argument("--tolerance", type=float, default=4.0)
    p_eval.set_defaults(func=_cmd_eval)

    p_bench = sub.add_parser("benchmark", help="Run synthetic Chinese CAD benchmark and generate HTML comparator")
    p_bench.add_argument("--out-dir", default="artifacts/benchmark")
    p_bench.add_argument("--preview-html", default="docs/preview.html")
    p_bench.add_argument("--with-ocr-hint", action="store_true", help="Include paired ocr_hint.json for text F1 check")
    p_bench.set_defaults(func=_cmd_benchmark)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
