"""Download monthly BTS Reporting Carrier On-Time Performance files and extract the CSVs.

Each month is saved as bts_<year>_<month>.csv. Files that already exist are skipped,
so an interrupted run can simply be re-run.

Usage: uv run python scripts/download_bts.py --years 2018 --months 11 --out data/raw/bts
"""
import argparse
import time
import zipfile
from http.client import IncompleteRead
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

# pattern confirmed in the transtats PREZIP listing for 2015; a few recent months use a different name
URL = ("https://transtats.bts.gov/PREZIP/"
       "On_Time_Reporting_Carrier_On_Time_Performance_1987_present_{year}_{month}.zip")


def parse_months(spec):
    if "-" in spec:
        start, end = spec.split("-")
        return list(range(int(start), int(end) + 1))
    return [int(m) for m in spec.split(",")]


def download(url, dest, attempts=4):
    # a .part name means a killed download never looks finished
    tmp = dest.with_name(dest.name + ".part")
    for i in range(attempts):
        try:
            req = Request(url, headers={"User-Agent": "uva-ds7200-class-project"})
            with urlopen(req, timeout=300) as resp, open(tmp, "wb") as f:
                # stream in 1 MB chunks so a large zip never sits in memory
                while chunk := resp.read(1 << 20):
                    f.write(chunk)
            tmp.rename(dest)
            return
        # OSError also covers connections dropped mid-download, not just failed connects
        except (OSError, IncompleteRead) as e:
            # a 404 means the file doesn't exist, so retrying can't help
            if isinstance(e, HTTPError) and e.code == 404:
                raise RuntimeError(f"not found: {url}; check the year/month") from e
            if i == attempts - 1:
                break
            wait = 5 * 2 ** i
            print(f"  attempt {i + 1} failed ({e}); retrying in {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"gave up on {url} after {attempts} attempts")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--years", nargs="+", type=int, required=True)
    parser.add_argument("--months", default="1-12")
    parser.add_argument("--out", type=Path, default=Path("data/raw/bts"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    for year in args.years:
        for month in parse_months(args.months):
            csv_path = args.out / f"bts_{year}_{month:02d}.csv"
            if csv_path.exists():
                print(f"skip {csv_path.name}")
                continue
            zip_path = args.out / f"bts_{year}_{month:02d}.zip"
            print(f"downloading {year}-{month:02d}")
            download(URL.format(year=year, month=month), zip_path)

            # a bad url can return an html error page with status 200 instead of a 404
            if not zipfile.is_zipfile(zip_path):
                zip_path.unlink()
                raise RuntimeError(f"{year}-{month} did not return a zip; check the url pattern")

            with zipfile.ZipFile(zip_path) as zf:
                members = [m for m in zf.namelist() if m.lower().endswith(".csv")]
                if len(members) != 1:
                    raise RuntimeError(f"expected one csv in zip, found {members}")
                tmp = csv_path.with_name(csv_path.name + ".part")
                with zf.open(members[0]) as src, open(tmp, "wb") as dst:
                    while chunk := src.read(1 << 20):
                        dst.write(chunk)
                tmp.rename(csv_path)
            # the csv is the raw copy we keep; the zip would only double disk use
            zip_path.unlink()
            # be polite to a government server
            time.sleep(2)


if __name__ == "__main__":
    main()