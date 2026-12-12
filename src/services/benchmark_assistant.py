from __future__ import annotations

import pandas as pd


def get_advisory_market_benchmarks() -> pd.DataFrame:
    """
    Advisory open-source Ramadan e-commerce & logistics benchmark references (BR-09).
    Strictly informational; never auto-overwrites user forecast parameters.
    """
    return pd.DataFrame(
        [
            {
                "Source": "Bank Indonesia (BI) — Digital Payment & E-Commerce Statistics",
                "Category": "Macro E-Commerce GMV & Volume",
                "Typical_Ramadan_Uplift_Range": "+18% to +32% vs. Regular Month",
                "Advisory_Note": "Strongest acceleration in Weeks 1-3 of Ramadan driven by THR disbursement and Double Day promos.",
            },
            {
                "Source": "Google, Temasek & Bain — e-Conomy SEA Report (Indonesia)",
                "Category": "Sectoral E-Commerce Growth",
                "Typical_Ramadan_Uplift_Range": "+15% to +25% YoY Structural Growth",
                "Advisory_Note": "Beauty, FMCG, Fashion, and Livestream commerce lead Ramadan order velocity.",
            },
            {
                "Source": "BPS (Badan Pusat Statistik) — Retail & Logistics Mobility Brief",
                "Category": "Holiday Logistics & Cut-Off Impact",
                "Typical_Ramadan_Uplift_Range": "-35% to -60% during H-7 to H+2 Cut-Off",
                "Advisory_Note": "Intercity heavy-trucking restrictions during Mudik shift volume toward Instant/Same-Day intra-city couriers.",
            },
        ]
    )