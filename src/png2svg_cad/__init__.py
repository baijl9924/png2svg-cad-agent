"""Engineering drawing PNG-to-SVG vectorization engine."""

from .pipeline import PipelineConfig, VectorizeResult, vectorize_array, vectorize_file
from .schema import (
    ALL_VALID_SEMANTIC_NAMES,
    SEMANTIC_CLASSES,
    ArcPrimitive,
    CirclePrimitive,
    LinePrimitive,
    TextPrimitive,
    VectorDocument,
    to_svg,
)

__version__ = "0.1.0"

__all__ = [
    "ALL_VALID_SEMANTIC_NAMES",
    "ArcPrimitive",
    "CirclePrimitive",
    "LinePrimitive",
    "PipelineConfig",
    "SEMANTIC_CLASSES",
    "TextPrimitive",
    "VectorDocument",
    "VectorizeResult",
    "__version__",
    "to_svg",
    "vectorize_array",
    "vectorize_file",
]
