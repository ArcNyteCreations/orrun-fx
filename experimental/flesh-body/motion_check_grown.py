# SPDX-License-Identifier: GPL-3.0-or-later
"""``motion_check.py``'s walk and run for the body grown in the app alone: all three bodies take longer than one job may.

    slang-render cmd=experimental/flesh-body/motion_check_grown.py app=true target=moonhome"""

import motion_check

motion_check.BODIES, motion_check.SHOTS = ("grown",), ("walk", "run")
motion_check.main()
