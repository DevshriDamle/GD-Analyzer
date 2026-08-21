"""Framework-free core for GD Analyzer.

Import order matters only in that `pipeline` pulls the rest together; every other
module stands alone and is independently testable.
"""

__all__ = [
    'analysis',
    'attribute',
    'audio',
    'diarize',
    'pipeline',
    'report',
    'transcribe',
]
