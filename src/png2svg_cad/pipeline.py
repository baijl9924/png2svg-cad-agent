"""End-to-end 5-stage engineering drawing PNG -> semantic SVG pipeline."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from .ocr import OcrAdapter, auto_select_ocr, parse_instruction_md
from .preprocess import load_image, preprocess_image
from .primitives import extract_primitives
from .schema import VectorDocument, to_svg
from .semantics import SemanticRefiner, classify_semantics
from .validator import (
    RasterMetrics,
    ValidationReport,
    evaluate_rasters,
    rasterize_doc,
    validate_svg,
)


@dataclass
class PipelineConfig:
    rdp_epsilon: float = 1.6
    spur_len: int = 5
    snap_radius: float = 3.5
    reconstruct_dashes: bool = True
    mask_text: bool = True
    include_layer_groups: bool = True
    colorize: bool = False
    solid_half_width: Optional[float] = None
    tolerance_px: float = 4.0


@dataclass
class VectorizeResult:
    doc: VectorDocument
    svg: str
    elapsed_sec: float
    validation: ValidationReport
    self_metrics: RasterMetrics
    ocr_backend: str
    semantic_counts: Dict[str, int] = field(default_factory=dict)


def vectorize_array(
    gray_u8: np.ndarray,
    rgb_u8: Optional[np.ndarray] = None,
    *,
    config: Optional[PipelineConfig] = None,
    ocr_adapter: Optional[OcrAdapter] = None,
    semantic_refiner: Optional[SemanticRefiner] = None,
    instruction_info: Optional[Dict[str, object]] = None,
) -> VectorizeResult:
    """Run full vectorization pipeline on an in-memory image array."""
    t0 = time.perf_counter()
    cfg = config or PipelineConfig()
    adapter = ocr_adapter or auto_select_ocr()

    # Stage 1: Adaptive preprocessing, stroke-width separation & text-region masking.
    prep = preprocess_image(
        gray_u8,
        rgb_u8,
        mask_text=cfg.mask_text,
        solid_half_width=cfg.solid_half_width,
    )

    # Stage 2: Primitive extraction & geometric regularization.
    lines, arcs, circles, _skel = extract_primitives(
        prep,
        rdp_epsilon=cfg.rdp_epsilon,
        spur_len=cfg.spur_len,
        snap_radius=cfg.snap_radius,
        reconstruct_dashes=cfg.reconstruct_dashes,
    )

    # Stage 3: Engineering semantic classification & pluggable OCR.
    sem_counts = classify_semantics(lines, arcs, circles, prep)
    texts = adapter.recognize(prep.gray_u8, prep.text_candidates)

    doc = VectorDocument(
        width=prep.width,
        height=prep.height,
        lines=lines,
        arcs=arcs,
        circles=circles,
        texts=texts,
        metadata={
            "inverted": prep.inverted,
            "is_bimodal": prep.is_bimodal,
            "thresholds": prep.thresholds,
            "text_candidate_count": len(prep.text_candidates),
            "ocr_backend": adapter.name,
            "instruction": instruction_info or {},
        },
    )

    if semantic_refiner is not None:
        doc = semantic_refiner.refine(doc, prep.gray_u8)
        sem_counts = doc.semantic_counts

    # Serialize SVG.
    svg_text = to_svg(
        doc,
        colorize=cfg.colorize,
        include_layer_groups=cfg.include_layer_groups,
    )

    # Stage 4: Self-check schema validity & geometry-only fidelity against non-text raster.
    validation = validate_svg(svg_text, expected_size=(prep.width, prep.height))
    pred_mask = rasterize_doc(doc, stroke_scale=1.0)
    # Compare geometry against rasterized non-text lines (linework + solid boundaries).
    geom_ref_mask = prep.linework_mask | prep.solid_boundary_mask
    self_metrics = evaluate_rasters(pred_mask, geom_ref_mask, tolerance_px=cfg.tolerance_px)

    elapsed = time.perf_counter() - t0
    return VectorizeResult(
        doc=doc,
        svg=svg_text,
        elapsed_sec=elapsed,
        validation=validation,
        self_metrics=self_metrics,
        ocr_backend=adapter.name,
        semantic_counts=sem_counts,
    )


def vectorize_file(
    input_path: str | Path,
    output_path: Optional[str | Path] = None,
    *,
    config: Optional[PipelineConfig] = None,
    instruction_path: Optional[str | Path] = None,
    ocr_json: Optional[str | Path] = None,
    semantic_refiner: Optional[SemanticRefiner] = None,
) -> VectorizeResult:
    """Load an engineering drawing PNG from disk, vectorize, and optionally write SVG."""
    gray_u8, rgb_u8 = load_image(str(input_path))
    info = parse_instruction_md(instruction_path)
    adapter = auto_select_ocr(ocr_json=ocr_json)
    result = vectorize_array(
        gray_u8,
        rgb_u8,
        config=config,
        ocr_adapter=adapter,
        semantic_refiner=semantic_refiner,
        instruction_info=info,
    )
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(result.svg, encoding="utf-8")
    return result
