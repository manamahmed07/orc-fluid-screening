"""Allow ``python -m orcscreen`` as an alias of the ``orc-screen`` command."""

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
