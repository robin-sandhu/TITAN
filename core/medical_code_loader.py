import csv
import difflib
import gzip
import json
import re
from pathlib import Path
from typing import Any, Dict


class MedicalCodeLoader:
    """
    Offline loader for global medical ontologies.

    Features:
    - Loads compressed (gzip) or plain JSON/CSV definitions.
    - Fuzzy matching for text descriptions.
    - Fast lookup for standardized codes.
    """

    def __init__(self, kb_path: str = "knowledge_base"):
        # Anchor path relative to module location if default
        if kb_path == "knowledge_base":
            self.kb_path = Path(__file__).parent.parent / "knowledge_base"
        else:
            self.kb_path = Path(kb_path)

        self.code_map: Dict[str, Dict[str, Any]] = {}  # Code -> {desc, type, source}
        self.text_index: Dict[str, str] = {}  # Lowercase Desc -> Code
        self.clean_index: Dict[
            str, str
        ] = {}  # Spaceless Lower Desc -> Code (for segmentation)

        self.regex_patterns = [
            (r"^[A-Z][0-9][0-9](\.[0-9]+)?$", "ICD-10"),  # Standard ICD-10
            (r"^[0-9]{4,5}-[0-9]$", "LOINC"),  # LOINC
            (r"^QN[0-9]+[A-Z]?$", "WHO-GSHS"),  # WHO Survey Questions
            (r"^[A-Z]{2}[0-9]{5}$", "CPT"),  # CPT
        ]
        self._load_knowledge_base()

    def _load_knowledge_base(self):
        """Load all definitions from knowledge_base directory."""
        if not self.kb_path.exists():
            # Try falling back to local dir if module anchor fails (e.g. running script directly)
            if Path("knowledge_base").exists():
                self.kb_path = Path("knowledge_base")
            else:
                print(f"Warning: {self.kb_path} not found. Creating empty.")
                self.kb_path.mkdir(parents=True, exist_ok=True)
                return

        # Load all .json, .csv, and .json.gz files
        files = (
            list(self.kb_path.glob("**/*.json"))
            + list(self.kb_path.glob("**/*.json.gz"))
            + list(self.kb_path.glob("**/*.csv"))
        )

        for f in files:
            try:
                self._load_file(f)
            except Exception as e:
                print(f"Error loading {f}: {e}")

    def _load_file(self, path: Path):
        data = {}
        if path.suffix == ".gz":
            with gzip.open(path, "rt", encoding="utf-8") as f:
                data = json.load(f)
        elif path.suffix == ".json":
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        elif path.suffix == ".csv":
            # Assume CSV format: Code, Description, Type
            with open(path, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    # Normalized keys
                    code = row.get("Code") or row.get("code")
                    desc = row.get("Description") or row.get("description")
                    vtype = row.get("Type") or row.get("type", "Generic")
                    if code and desc:
                        data[code] = {"description": desc, "type": vtype}

        # Merge into master index
        for code, info in data.items():
            # If simple string value, normalize
            if isinstance(info, str):
                info = {"description": info, "type": "Unknown"}

            self.code_map[code] = info
            self.code_map[code.upper()] = info  # Case insensitive code lookup

            # Index text for fuzzy matching
            # Support both 'description' (standard) and 'd' (compressed) keys
            desc = info.get("description") or info.get("d", "")
            desc = desc.lower()
            if desc:
                self.text_index[desc] = code
                # Add to clean index for segmentation (spaceless)
                clean_desc = re.sub(r"[^a-z]", "", desc)
                if len(clean_desc) > 3:  # Only index reasonable length terms
                    self.clean_index[clean_desc] = code

    def identify(self, query: str) -> Dict[str, Any]:
        """
        Identify a column name or value.
        Returns matches: {"match_type": "EXACT|FUZZY|REGEX", "info": ...}
        """
        q = query.strip()
        q_upper = q.upper()
        q_lower = q.lower()

        # 1. Exact Code Match
        if q_upper in self.code_map:
            return {"match_type": "CODE_EXACT", "info": self.code_map[q_upper]}

        # 2. Exact Text Match
        if q_lower in self.text_index:
            code = self.text_index[q_lower]
            return {"match_type": "TEXT_EXACT", "info": self.code_map[code]}

        # 3. Regex Pattern Match
        for pattern, ptype in self.regex_patterns:
            if re.match(pattern, q_upper):
                return {
                    "match_type": "REGEX_PATTERN",
                    "info": {"type": ptype, "description": "Pattern Match"},
                }

        # 4. Fuzzy Text Match (Expensive, use only for unmapped columns)
        matches = difflib.get_close_matches(
            q_lower, self.text_index.keys(), n=1, cutoff=0.85
        )
        if matches:
            code = self.text_index[matches[0]]
            return {"match_type": "TEXT_FUZZY", "info": self.code_map[code]}

        # 5. Fuzzy Segmentation (Merged Words)
        # e.g. "hadheartattack" -> "heart attack"
        segmented = self.segment_text(q_lower)
        if segmented:
            # Return the first/longest medical term found
            # In future we could return list, but identify() expects one primary Concept
            term = segmented[0]  # Longest/First
            # Note: segment_text returns 'clean' terms, which map to clean_index keys
            # But wait, segment_text finds substrings in clean_text.
            # If we match against clean_index keys (spaceless), we get the code directly.
            # If we match against text_index keys (with spaces), we can't find them in spaceless string.
            # My logic in segment_text below uses clean_index.

            # The term returned is the KEY in clean_index.
            code = self.clean_index[term]
            return {
                "match_type": "SEGMENTED_MATCH",
                "info": self.code_map[code],
                "original_segments": segmented,
            }

        return {"match_type": "UNKNOWN", "info": None}

    def segment_text(self, text: str) -> list[str]:
        """
        Exhaustive Substring Search to find ALL medical terms in merged strings.
        Prioritizes LONGEST terms.
        Input: "hadheartattack"
        Output: ["heartattack", "heart", "attack"] (cleaned keys)
        """
        # Remove non-alpha for segmentation search
        clean_text = re.sub(r"[^a-z]", "", text)
        n = len(clean_text)

        # Heuristic: Only run if text length > 4 to avoid noise
        if n < 5:
            return []

        found_terms = []
        # Check all substrings length 4 to 35
        # O(N^2) but N is small (column value len < 100 usually)
        # Iterate by length (descending) to find longest matches first
        found_set = set()

        for length in range(35, 3, -1):
            for i in range(n - length + 1):
                candidate = clean_text[i : i + length]
                if candidate in self.clean_index:
                    if candidate not in found_set:
                        found_terms.append(candidate)
                        found_set.add(candidate)

        return found_terms


# Global singleton
loader = MedicalCodeLoader()
