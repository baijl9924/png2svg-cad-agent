"""Pluggable OCR adapter and instruction.md parser for engineering drawings."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Protocol, Sequence, Tuple

import numpy as np

from .schema import TextPrimitive


@dataclass
class TextBoxCandidate:
    """Detected compact text region before OCR recognition."""

    x: int
    y: int
    w: int
    h: int
    angle_deg: float = 0.0


class OcrAdapter(Protocol):
    name: str

    def recognize(
        self,
        gray_u8: np.ndarray,
        candidates: Sequence[TextBoxCandidate],
    ) -> List[TextPrimitive]:
        ...


class NullOcrAdapter:
    name = "none"

    def recognize(
        self,
        gray_u8: np.ndarray,
        candidates: Sequence[TextBoxCandidate],
    ) -> List[TextPrimitive]:
        return []


class ExternalJsonOcrAdapter:
    """Load OCR annotations from JSON (useful for intranet VLM/OCR pipelines).

    Expected JSON schema: list of objects with keys
    text, x, y, font_size (or h/bbox), optional angle_deg, anchor, confidence.
    """

    name = "json"

    def __init__(self, json_path: str | Path) -> None:
        self.json_path = Path(json_path)

    def recognize(
        self,
        gray_u8: np.ndarray,
        candidates: Sequence[TextBoxCandidate],
    ) -> List[TextPrimitive]:
        raw = json.loads(self.json_path.read_text(encoding="utf-8"))
        items = raw.get("texts", raw) if isinstance(raw, dict) else raw
        results: List[TextPrimitive] = []
        for entry in items:
            text = str(entry.get("text", "")).strip()
            if not text:
                continue
            if "bbox" in entry and len(entry["bbox"]) == 4:
                bx, by, bw, bh = entry["bbox"]
                x = float(entry.get("x", bx))
                y = float(entry.get("y", by + bh * 0.85))
                font_size = float(entry.get("font_size", max(8.0, bh)))
            else:
                x = float(entry["x"])
                y = float(entry["y"])
                font_size = float(entry.get("font_size", entry.get("h", 20.0)))
            results.append(
                TextPrimitive(
                    text=text,
                    x=x,
                    y=y,
                    font_size=font_size,
                    angle_deg=float(entry.get("angle_deg", 0.0)),
                    anchor=str(entry.get("anchor", "start")),
                    confidence=float(entry.get("confidence", 1.0)),
                    source="json",
                )
            )
        return results


class RapidOcrAdapter:
    """Optional RapidOCR ONNX backend (pip install png2svg-cad-agent[rapidocr])."""

    name = "rapidocr"

    def __init__(self) -> None:
        from rapidocr_onnxruntime import RapidOCR  # type: ignore[import-not-found]

        self._engine = RapidOCR()

    def recognize(
        self,
        gray_u8: np.ndarray,
        candidates: Sequence[TextBoxCandidate],
    ) -> List[TextPrimitive]:
        out, _ = self._engine(gray_u8)
        results: List[TextPrimitive] = []
        if not out:
            return results
        for box, text, score in out:
            text = str(text).strip()
            if not text:
                continue
            pts = np.asarray(box, dtype=np.float32)
            # Top-left -> top-right vector gives orientation.
            dx = float(pts[1, 0] - pts[0, 0])
            dy = float(pts[1, 1] - pts[0, 1])
            angle_deg = float(np.degrees(np.arctan2(dy, dx)))
            left_h = float(np.hypot(pts[3, 0] - pts[0, 0], pts[3, 1] - pts[0, 1]))
            # Baseline anchor near bottom-left vertex.
            bx = float(pts[3, 0])
            by = float(pts[3, 1])
            results.append(
                TextPrimitive(
                    text=text,
                    x=bx,
                    y=by,
                    font_size=max(8.0, left_h * 0.9),
                    angle_deg=angle_deg if abs(angle_deg) > 2.0 else 0.0,
                    confidence=float(score),
                    source=self.name,
                )
            )
        return results


class PytesseractAdapter:
    """Optional Tesseract backend (pip install png2svg-cad-agent[ocr])."""

    name = "tesseract"

    def __init__(self, lang: str = "chi_sim+eng") -> None:
        import pytesseract  # type: ignore[import-not-found]

        self._pytesseract = pytesseract
        self._lang = lang
        pytesseract.get_tesseract_version()

    def recognize(
        self,
        gray_u8: np.ndarray,
        candidates: Sequence[TextBoxCandidate],
    ) -> List[TextPrimitive]:
        from PIL import Image

        img = Image.fromarray(gray_u8)
        data = self._pytesseract.image_to_data(
            img,
            lang=self._lang,
            output_type=self._pytesseract.Output.DICT,
        )
        results: List[TextPrimitive] = []
        n = len(data.get("text", []))
        for i in range(n):
            txt = str(data["text"][i]).strip()
            conf = float(data["conf"][i])
            if not txt or conf < 30.0:
                continue
            x = float(data["left"][i])
            y = float(data["top"][i])
            h = float(data["height"][i])
            results.append(
                TextPrimitive(
                    text=txt,
                    x=x,
                    y=y + h * 0.85,
                    font_size=max(8.0, h * 0.95),
                    confidence=conf / 100.0,
                    source=self.name,
                )
            )
        return results


def auto_select_ocr(ocr_json: Optional[str | Path] = None) -> OcrAdapter:
    """Pick the best available OCR backend without failing on minimal installs."""
    if ocr_json is not None:
        return ExternalJsonOcrAdapter(ocr_json)
    try:
        return RapidOcrAdapter()
    except Exception:
        pass
    try:
        return PytesseractAdapter()
    except Exception:
        pass
    return NullOcrAdapter()


def parse_instruction_md(path: Optional[str | Path]) -> Dict[str, object]:
    """Extract optional metadata hints from Tianchi instruction.md."""
    info: Dict[str, object] = {}
    if path is None:
        return info
    p = Path(path)
    if not p.exists():
        return info
    text = p.read_text(encoding="utf-8", errors="replace")
    info["raw_length"] = len(text)
    size_match = re.search(r"(\d{3,5})\s*[x×]\s*(\d{3,5})", text)
    if size_match:
        info["declared_size"] = (int(size_match.group(1)), int(size_match.group(2)))
    if "结构" in text or "structural" in text.lower():
        info["discipline"] = "structural"
    elif "建筑" in text or "architectural" in text.lower():
        info["discipline"] = "architectural"
    return info


def text_center(item: TextPrimitive) -> Tuple[float, float]:
    """Approximate visual center of an SVG text element for matching/filtering."""
    approx_w = max(1, len(item.text)) * item.font_size * 0.65
    if item.anchor == "middle":
        cx = item.x
    elif item.anchor == "end":
        cx = item.x - approx_w * 0.5
    else:
        cx = item.x + approx_w * 0.5
    cy = item.y - item.font_size * 0.4
    return (cx, cy)
