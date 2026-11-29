"""
AuditLens compliance verification script.
Checks all project source files and documentation for:
1. Zero emojis
2. Zero banned words: 'powerful', 'seamless', 'intelligent', 'AI-powered', 'unlock', 'insights', 'copilot'
3. Design palette compliance (Grayscale + User-Selected FinTech Status Colors)
"""

import os
import re
import sys

BANNED_WORDS = [
    r"\bpowerful\b",
    r"\bseamless\b",
    r"\bintelligent\b",
    r"\bAI-powered\b",
    r"\bunlock\b",
    r"\binsights\b",
    r"\bcopilot\b",
]

# Emoji regex covering common unicode emoji ranges
EMOJI_PATTERN = re.compile(
    r"[\U0001F600-\U0001F64F"  # emoticons
    r"\U0001F300-\U0001F5FF"  # symbols & pictographs
    r"\U0001F680-\U0001F6FF"  # transport & map
    r"\U0001F700-\U0001F77F"  # alchemical symbols
    r"\U0001F780-\U0001F7FF"  # Geometric Shapes Extended
    r"\U0001F800-\U0001F8FF"  # Supplemental Arrows-C
    r"\U0001F900-\U0001F9FF"  # Supplemental Symbols and Pictographs
    r"\U0001FA00-\U0001FA6F"  # Chess Symbols
    r"\U0001FA70-\U0001FAFF"  # Symbols and Pictographs Extended-A
    r"\U00002702-\U000027B0"  # Dingbats
    r"\U000024C2-\U0001F251"
    r"]+",
    flags=re.UNICODE,
)

# Color regex: look for hex colors #xxxxxx or #xxx or rgb/rgba/hsl
HEX_COLOR_PATTERN = re.compile(r"#(?:[0-9a-fA-F]{3,8})\b")

# Allowed FinTech Palette (Approved by user request)
ALLOWED_HEX_CODES = {
    # Grayscales
    "ffffff", "111111", "222222", "333333", "444444", "666666", "888888", "aaaaaa",
    "cccccc", "dddddd", "e5e5e5", "eeeeee", "f0f0f0", "f6f6f6", "fafafa", "000000",
    # Slate / Charcoal
    "0f172a", "1e293b", "334155", "475569", "64748b", "94a3b8", "cbd5e1", "e2e8f0", "f1f5f9", "f8fafc",
    # FinTech Crimson (Fraud)
    "dc2626", "fef2f2", "fecaca", "f87171", "991b1b", "7f1d1d", "b91c1c", "ef4444",
    # FinTech Amber (Suspicious)
    "d97706", "fffbeb", "fde68a", "fbbf24", "92400e", "78350f", "b45309", "f59e0b",
    # FinTech Emerald (Normal)
    "059669", "ecfdf5", "a7f3d0", "34d399", "065f46", "047857", "10b981",
    # FinTech Blue (Brand / Primary)
    "2563eb", "eff6ff", "bfdbfe", "1d4ed8", "3b82f6", "60a5fa",
}

def is_allowed_hex(hex_str: str) -> bool:
    h = hex_str.lstrip("#").lower()
    if len(h) == 3:
        h = h[0]*2 + h[1]*2 + h[2]*2
    if h in ALLOWED_HEX_CODES:
        return True
    # Grayscale check
    if len(h) == 6 or len(h) == 8:
        r, g, b = h[0:2], h[2:4], h[4:6]
        return r == g == b
    return False

FILES_TO_CHECK = []
for root, dirs, files in os.walk("."):
    if any(p in root for p in [".venv", ".git", "__pycache__", ".pytest_cache", "data", "artifacts"]):
        continue
    for f in files:
        if f == "verify_compliance.py":
            continue
        if f.endswith((".py", ".md", ".toml", ".html", ".txt")):
            FILES_TO_CHECK.append(os.path.join(root, f))

def check_file(path):
    issues = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        content = f.read()

    # 1. Emoji check
    for match in EMOJI_PATTERN.finditer(content):
        issues.append(f"Emoji found '{match.group()}' at position {match.start()}")

    # 2. Banned words check
    for pattern in BANNED_WORDS:
        for match in re.finditer(pattern, content, re.IGNORECASE):
            line_start = content.rfind("\n", 0, match.start()) + 1
            line_end = content.find("\n", match.end())
            if line_end == -1:
                line_end = len(content)
            line = content[line_start:line_end].strip()
            issues.append(f"Banned word '{match.group()}' in line: {line}")

    # 3. Hex colors check
    for match in HEX_COLOR_PATTERN.finditer(content):
        hex_code = match.group()
        if not is_allowed_hex(hex_code):
            line_start = content.rfind("\n", 0, match.start()) + 1
            line_end = content.find("\n", match.end())
            line = content[line_start:line_end].strip()
            issues.append(f"Unauthorized hex color '{hex_code}' in line: {line}")

    return issues

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    total_issues = 0
    print(f"Checking {len(FILES_TO_CHECK)} files for compliance...")
    for file_path in sorted(FILES_TO_CHECK):
        issues = check_file(file_path)
        if issues:
            print(f"\n[FAIL] {file_path}:")
            for iss in issues:
                print(f"  - {iss}")
            total_issues += len(issues)
        else:
            print(f"[OK] {file_path}")

    print("\n" + "=" * 50)
    if total_issues == 0:
        print("COMPLIANCE VERIFICATION PASSED: 0 issues found.")
        sys.exit(0)
    else:
        print(f"COMPLIANCE VERIFICATION FAILED: {total_issues} issues found.")
        sys.exit(1)
