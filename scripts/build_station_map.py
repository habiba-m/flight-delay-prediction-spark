"""Map each BTS airport (IATA code) to the station ID IEM uses, from OurAirports.

IEM names lower-48 stations by FAA ID (the ICAO code minus its leading K) and all
others by full ICAO code. Writes data_config/iem_station_ids.csv.

Note on dates: OurAirports is a current snapshot, but the flights are from 2018. Codes
that no longer appear under the airport's IATA field are set by hand in OVERRIDES:
PBI (recoded to DJT) and ISN (airport closed; code kept only as a keyword). Any other
change shows up below as "not in ourairports", or in the download's missing_stations.txt;
the coordinate check catches a code that now points to a different station.

Usage: uv run python scripts/build_station_map.py
"""
from pathlib import Path

import pandas as pd

from download_weather import airports_from_bts

OURAIRPORTS = Path("data/external/ourairports_airports.csv")
OUT = Path("data_config/iem_station_ids.csv")

# airports whose 2018 bts code no longer appears in ourairports' iata field
OVERRIDES = pd.DataFrame([
    # iem files kpbi's reports under djt; coordinates from ourairports' kdjt row
    {"iata": "PBI", "iem_id": "DJT", "name": "Palm Beach International (now DJT)",
     "lat": "26.683201", "lon": "-80.095596"},
    # williston's airport in 2018; closed since, and ourairports keeps isn only as a keyword
    {"iata": "ISN", "iem_id": "ISN", "name": "Sloulin Field International (closed)",
     "lat": "48.177898", "lon": "-103.641998"},
])


def main():
    codes = airports_from_bts(Path("data/raw/bts"))
    oa = pd.read_csv(OURAIRPORTS, dtype=str, keep_default_na=False)
    oa = oa[oa["iata_code"].isin(codes)]
    # the dictionary says closed_airport but the data uses closed; exclude both so a dead airport can't claim a code
    oa = oa[~oa["type"].isin(["closed", "closed_airport"])]
    dupes = oa[oa["iata_code"].duplicated(keep=False)]
    if not dupes.empty:
        raise SystemExit(f"iata codes with several matches:\n{dupes[['iata_code', 'name', 'type', 'icao_code']]}")

    # some rows leave icao_code empty but fill gps_code, which is the icao code when one exists
    icao = oa["icao_code"].where(oa["icao_code"] != "", oa["gps_code"])
    oa["iem_id"] = icao.where(~icao.str.startswith("K"), icao.str[1:])
    out = oa.rename(columns={"iata_code": "iata", "latitude_deg": "lat", "longitude_deg": "lon"})
    out = out[["iata", "iem_id", "name", "lat", "lon"]]
    out = pd.concat([out[~out["iata"].isin(OVERRIDES["iata"])], OVERRIDES]).sort_values("iata")

    not_found = sorted(set(codes) - set(out["iata"]))
    print(f"{len(out)} of {len(codes)} airports mapped; not in ourairports: {not_found or 'none'}")
    print(f"overrides: {' '.join(OVERRIDES['iata'])}")
    no_id = out[out["iem_id"] == ""]
    if not no_id.empty:
        print(f"no iem id found (download will fall back to the iata code):\n{no_id.to_string(index=False)}")
    print(out[out["iata"] != out["iem_id"]].to_string(index=False))
    out.to_csv(OUT, index=False)


if __name__ == "__main__":
    main()