from pathlib import Path
from setuptools import find_namespace_packages, setup

setup(
    name="liger-indexer",
    version="0.1.0",
    description="Low-bit grouped retrieval for sparse attention indexers",
    python_requires=">=3.10",
    entry_points={"sglang.srt.plugins": ["liger=indexer_method.sglang_plugin:register"]},
    packages=find_namespace_packages(include=["indexer_method*"]),
    package_data={"indexer_method": [str(p.relative_to("indexer_method")) for p in Path("indexer_method").rglob("*") if p.is_file() and p.suffix in (".json", ".cu", ".cuh", ".cpp", ".h", ".hpp", ".md")]},
)
