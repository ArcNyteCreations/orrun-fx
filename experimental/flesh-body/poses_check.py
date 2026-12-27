# SPDX-License-Identifier: GPL-3.0-or-later
"""motion_check.py's seven test poses alone, on all three bodies: about an hour on a RTX 4080, where the whole of it takes over two.

    slang-render cmd=experimental/flesh-body/poses_check.py app=true target=moonhome"""

from motion_check import main

if __name__ == "__main__":
    main(shots=("poses",))
