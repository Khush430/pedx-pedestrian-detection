"""Dataset-specific annotation parsers, all producing :class:`pedx.core.types.ImageAnnotation`."""

from .crowdhuman import convert_crowdhuman
from .mot import convert_mot, convert_mot_sequence
from .widerperson import convert_widerperson

__all__ = [
    "convert_crowdhuman",
    "convert_mot",
    "convert_mot_sequence",
    "convert_widerperson",
]
