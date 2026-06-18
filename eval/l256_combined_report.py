#!/usr/bin/env python3
"""Combined L=256-vs-L=128 report: prints BOTH the ck1000 (early, epoch ~0.27) and ck2000
(matched verdict) tables in one go, so a single eval job + single monitor delivers both. Used
by eval_monitor.py (one report module per job) when ck1000 and ck2000 are swept in one job.
"""
import l256_ck1000_report
import l256_ablation_report


def main():
    print("### ck1000 (early, epoch ~0.27) -- L=256 robust (186720) vs L=128 (186544) ###")
    l256_ck1000_report.main()
    print()
    print("### ck2000 (matched verdict) -- L=256 robust (186720) vs L=128 (186544) ###")
    l256_ablation_report.main()


if __name__ == "__main__":
    main()
