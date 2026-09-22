"""Create a source-only GitHub-ready archive with an explicit inclusion list."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
FILES = [
    "README.md",
    "LICENSE",
    "NOTICE",
    "CONTRIBUTING.md",
    "pyproject.toml",
    "requirements.txt",
    "MANIFEST.in",
    ".gitignore",
    ".gitattributes",
    "app.py",
    "启动工作台.bat",
    "安装界面依赖.bat",
    "安装GPU支持.bat",
    "工作台使用说明.md",
]
DIRECTORIES = [
    "src",
    "training",
    "configs",
    "tools",
    "inference",
    "examples",
    "tests",
    ".github",
]
SUFFIXES = {".py", ".md", ".yaml", ".yml", ".json", ".jsonl", ".sh", ".html", ".css", ".js"}


def main():
    destination = ROOT / "dist" / "hq-sd3-training.zip"
    destination.parent.mkdir(exist_ok=True)
    paths = [ROOT / name for name in FILES]
    for directory in DIRECTORIES:
        paths.extend(
            path
            for path in (ROOT / directory).rglob("*")
            if path.is_file()
            and path.suffix in SUFFIXES
            and not {"__pycache__", "legacy"}.intersection(path.parts)
        )
    with ZipFile(destination, "w", compression=ZIP_DEFLATED) as archive:
        for path in sorted(paths):
            archive.write(path, Path("hq-sd3-training") / path.relative_to(ROOT))
    print(f"{destination} ({len(paths)} files)")


if __name__ == "__main__":
    main()
