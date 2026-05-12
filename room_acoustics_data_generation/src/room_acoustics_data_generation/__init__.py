"""Room acoustics data-generation package.

This package contains only data-generation, data-preparation, validation,
and visualization utilities. It intentionally does not contain neural network
model definitions or training loops.
"""

from .config import DataConfig, load_config, load_yaml
from .paths import find_project_root

__all__ = ["DataConfig", "load_config", "load_yaml", "find_project_root"]
__version__ = "0.1.0"
