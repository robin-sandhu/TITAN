import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent / "core"))
from core.TITAN import main  # noqa: E402

if __name__ == "__main__":
    main()
