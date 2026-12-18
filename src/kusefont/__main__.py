"""`python -m kusefont` で GUI、引数があれば CLI を起動する。"""

import sys


def _run() -> None:
    if len(sys.argv) > 1:
        from kusefont.cli import main
    else:
        from kusefont.gui.app import main
    main()


if __name__ == "__main__":
    _run()
