"""Learned demand forecasting for fleetsim's repositioning policy.

Research code that sits beside the simulator rather than inside it. The
simulator side of the integration is `fleetsim.world.learned_forecast`, which
only reads the forecasts this package writes; it never imports lightgbm.

Pipeline (each module is runnable with `uv run python -m forecasting.<name>`):

    download   raw TLC HVFHV files for the training window
    counts     requests per (zone, 15-minute bucket), fleetsim's own filters
    evaluate   Step 3: train, calibrate, score against baselines
    export     Step 4: per-day retrain and rolling forecasts for the sim days
    run_experiment   Step 6: every mode x day x seed, paired intervals
"""

import datetime as dt

BUCKET_SECONDS = 900  # 15 minutes
BUCKETS_PER_DAY = 96

# Eight weeks before the first simulated day, through the last simulated day.
# Weekends are kept: lag features need a continuous series.
WINDOW_START = dt.date(2024, 4, 29)  # Monday
SIM_DAYS = tuple(dt.date(2024, 6, d) for d in range(24, 29))  # Mon 24 - Fri 28
WINDOW_END = dt.date(2024, 6, 29)  # exclusive

# US federal holidays inside the window.
HOLIDAYS = frozenset({dt.date(2024, 5, 27), dt.date(2024, 6, 19)})  # Memorial Day, Juneteenth
