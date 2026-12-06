"""Download ASOS/METAR weather from the Iowa Environmental Mesonet (IEM) for every airport
that appears as an origin or destination in the BTS files.

Expects the prezipped BTS column names (Origin, Dest). Each airport is requested under its
IEM station ID from data_config/iem_station_ids.csv (built by scripts/build_station_map.py),
because IEM uses FAA IDs in the lower 48 and ICAO IDs elsewhere, while BTS uses IATA codes.

Saves one file per airport for the requested UTC window as asos_<iata>_<start>_<end>.csv,
with an added first column, airport (the BTS IATA code), before IEM's own station column.
Join weather to flights on airport, not station. Existing files are skipped, so an
interrupted run can simply be re-run. Airports with no data are listed in
missing_stations.txt as iata,iem_id,start,end.

Pad the window by a day on each side of the flight dates: late-evening local flights fall on
the next UTC day, and lagged weather features reach back before the first flight.

Usage: uv run python -u scripts/download_weather.py --start 2018-10-31 --end 2018-12-02
"""
import argparse
import time
from datetime import date
from http.client import IncompleteRead
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd

SERVICE = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"


def airports_from_bts(bts_dir):
    paths = sorted(Path(bts_dir).glob("*.csv"))
    # fail loudly, or a wrong path looks like a successful run with zero stations
    if not paths:
        raise SystemExit(f"no csv files in {bts_dir}")
    codes = set()
    for path in paths:
        # usecols reads two columns instead of the full ~100-column row
        df = pd.read_csv(path, usecols=["Origin", "Dest"], dtype=str)
        codes.update(df["Origin"].dropna())
        codes.update(df["Dest"].dropna())
    return sorted(codes)


def fetch(params, attempts=5):
    url = f"{SERVICE}?{urlencode(params, doseq=True)}"
    for i in range(attempts):
        try:
            req = Request(url, headers={"User-Agent": "uva-ds7200-class-project"})
            with urlopen(req, timeout=300) as resp:
                return resp.read().decode("utf-8")
        # OSError also covers connections dropped mid-download, not just failed connects
        except (OSError, IncompleteRead) as e:
            # 422 means the request itself is too big or malformed, so retrying can't help
            if isinstance(e, HTTPError) and e.code == 422:
                raise
            if i == attempts - 1:
                break
            wait = 5 * 2 ** i
            print(f"  attempt {i + 1} failed ({e}); retrying in {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"gave up on {url} after {attempts} attempts")


def main():
    parser = argparse.ArgumentParser()
    # date.fromisoformat rejects typos up front instead of after hundreds of empty requests
    parser.add_argument("--start", type=date.fromisoformat, required=True, help="utc start date, e.g. 2018-10-31")
    parser.add_argument("--end", type=date.fromisoformat, required=True, help="utc end date (exclusive), e.g. 2018-12-02")
    parser.add_argument("--bts-dir", type=Path, default=Path("data/raw/bts"))
    parser.add_argument("--station-map", type=Path, default=Path("data_config/iem_station_ids.csv"))
    parser.add_argument("--stations", nargs="+", help="override the airport list (iata codes), e.g. for a test run")
    parser.add_argument("--out", type=Path, default=Path("data/raw/weather"))
    args = parser.parse_args()
    if args.end <= args.start:
        raise SystemExit("--end must be after --start")
    args.out.mkdir(parents=True, exist_ok=True)

    stations = args.stations or airports_from_bts(args.bts_dir)
    smap = pd.read_csv(args.station_map, dtype=str)
    iem_ids = dict(zip(smap["iata"], smap["iem_id"]))
    # an unmapped airport falls back to its iata code, which silently fails outside the lower 48
    unmapped = sorted(set(stations) - set(iem_ids))
    if unmapped:
        print(f"warning: not in {args.station_map}, using iata code as-is: {' '.join(unmapped)}")
    print(f"{len(stations)} stations, {args.start} to {args.end} (utc)")

    missing_path = args.out / "missing_stations.txt"
    # start fresh each run, then append as we go so a crash keeps the list so far
    missing_path.write_text("")
    n_missing = 0

    for code in stations:
        iem_id = iem_ids.get(code, code)
        # dates in the name, so a run over a different window never skips these files
        dest = args.out / f"asos_{code}_{args.start}_{args.end}.csv"
        if dest.exists():
            continue
        params = {
            "station": iem_id,
            "data": "all",
            "sts": f"{args.start}T00:00Z",
            "ets": f"{args.end}T00:00Z",
            # utc avoids daylight-saving ambiguity; convert bts local times to match later
            "tz": "Etc/UTC",
            "format": "onlycomma",
            "latlon": "yes",
            "missing": "M",
            "trace": "T",
            # routine hourly reports plus specials issued when weather changes fast
            "report_type": [3, 4],
        }
        text = fetch(params)
        lines = text.strip().splitlines()
        # header-only response means iem has no station by that id
        if len(lines) <= 1:
            with open(missing_path, "a") as f:
                f.write(f"{code},{iem_id},{args.start},{args.end}\n")
            n_missing += 1
        else:
            # prefix each line instead of parsing, so iem's values are saved byte-for-byte
            lines = ["airport," + lines[0]] + [f"{code},{line}" for line in lines[1:]]
            tmp = dest.with_name(dest.name + ".part")
            tmp.write_text("\n".join(lines) + "\n")
            tmp.rename(dest)
        # iem rate-limits by ip, so stay at about one request per second
        # iem returned 429 on about half of requests at one per second, so wait longer
        time.sleep(3)

    print(f"done; {n_missing} stations with no data (see {missing_path})")


if __name__ == "__main__":
    main()