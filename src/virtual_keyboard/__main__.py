"""Allow running via ``python -m virtual_keyboard``."""

from virtual_keyboard.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
