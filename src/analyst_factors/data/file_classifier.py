"""Identify table exports by download names, field signatures and dictionaries."""

import re
from pathlib import Path


def table_code(filename: str, rules: dict) -> str:
    """Find a configured CSMAR name, allowing download and split suffixes."""
    stem = Path(filename).stem
    for code in rules:
        if re.fullmatch(re.escape(rules[code]["stem"]) + r"(?:_[a-z0-9]+)*", stem):
            return code
        suffix = r"(?:\d+|\s*\(\d+\)|\[DES\]\[(?:csv|xlsx?)\])*"
        if re.fullmatch(re.escape(code) + suffix, stem, re.IGNORECASE):
            return code
    return ""


def read_dictionary(path: Path) -> dict[str, str]:
    """Read official column labels, keeping source descriptions local."""
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            content = path.read_text(encoding=encoding)
            return dict(re.findall(r"^\s*([A-Za-z]\w*)\s*\[([^\]\r\n]+)\]", content, re.M))
        except UnicodeDecodeError:
            continue
    raise ValueError("无法解码字段说明")


def matching_dictionary(fields: list[str], dictionaries: list[dict], source: str, relative: str) -> dict:
    """Prefer an exact field match in the download folder, retaining version distinctions."""
    same_fields = [item for item in dictionaries if set(fields) == set(item["fields"])]
    same_folder = [item for item in same_fields if item["source"] == source
                   and Path(item["relative"]).parent == Path(relative).parent]
    matches = same_folder or same_fields
    if len({item["sha256"] for item in matches}) == 1:
        return matches[0]
    return {}
