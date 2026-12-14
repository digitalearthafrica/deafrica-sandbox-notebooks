from datetime import date, datetime, timezone
from difflib import SequenceMatcher
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import re
import unicodedata
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from IPython.display import display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DEFAULT_UID = "snwg7u50bd"  # Lake Ichkeul, Tunisia, used in the DE Africa WQMS example.
DEFAULT_NAME = "Lake Ichkeul, Tunisia"
DEFAULT_YEARS = (2019, 2023)
EXAMPLE_QUESTION = "How did water quality in Lake Ichkeul change between 2020 and 2023?"
UID_PATTERN = r"[0123456789bcdefghjkmnpqrstuvwxyz]{4,12}"
WATER_TERMS = re.compile(r"\b(lake|lagoon|reservoir|dam|pond|wetland|waterbody|water body|lac)\b", re.I)
YEAR = r"(?<!\w)[12][0-9]{3}(?!\w)"
DATE_SPAN = re.compile(
    rf"(?:\b(?:between|from|in|during|for|since|of)\s+(?:the years?\s+)?)?{YEAR}"
    rf"(?:\s*(?:and\s+(?:in\s+)?|to\s+|versus\s+|vs\.?\s*|[,–—/-]\s*){YEAR})?", re.I,
)
QUESTION_START = re.compile(
    r"^(?:(?:can|could|would|will) you\s+)?(?:please\s+)?"
    r"(?:(?:how|what)\s+)?(?:(?:did|has|have|was|is)\s+)?"
    r"(?:(?:compare|assess|analyse|analyze|check|look up|show(?: me)?|tell me about|"
    r"give me|summarise|summarize|monitor|happened)\s+)?(?:the\s+)?", re.I,
)
QUESTION_WORD = re.compile(r"^(?:how|what|can|could|compare|did|show|assess)\b", re.I)
WOFS = "wofs_ls_summary_annual"
WQMS = "wq_annual"
BANDS = {"tsm": "Total suspended matter", "chla": "Chlorophyll-a"}
NATIVE_RESOLUTION_M = 30
TARGET_GRID_SIDE = 950
TARGET_GRID_CELLS = 350_000
MAX_GRID_CELLS = 400_000
MAX_ANNUAL_DATASETS = 1_000
RULES = {
    "min_clear_observations_each_year": 10,
    "min_water_frequency_pct": 20.0,
    "min_wofs_coverage_pct": 70.0,
    "min_quality_coverage_pct": 50.0,
    "min_paired_pixels": 9,
    "frequency_drop_pp": 20.0,
    "affected_reference_area_pct": 25.0,
    "quality_median_increase_pct": 30.0,
}


def wikipedia_json(path, params):
    contact = os.environ.get("DEAFRICA_LOOKUP_CONTACT", "https://chatgpt.com/")
    url = f"https://en.wikipedia.org{path}?{urlencode(params)}"
    request = Request(url, headers={"User-Agent": f"WaterbodyDecisionNotebook/1.0 ({contact})"})
    try:
        with urlopen(request, timeout=12) as response:
            payload = json.load(response)
    except (URLError, TimeoutError, json.JSONDecodeError) as error:
        raise ValueError("Wikipedia name search is unavailable. Try again or enter a DE Africa ID.") from error
    if not isinstance(payload, dict) or "error" in payload:
        raise ValueError("Wikipedia name search failed. Try again or enter a DE Africa ID.")
    return payload


def name_words(name):
    letters = unicodedata.normalize("NFKD", name.casefold()).encode("ascii", "ignore").decode()
    return set(re.findall(r"[a-z0-9]+", WATER_TERMS.sub(" ", letters))) - {"of", "the", "de", "la", "du"}


@lru_cache(maxsize=48)
def named_locations(name):
    result = wikipedia_json("/w/rest.php/v1/search/page", {"q": name, "limit": 12})
    asked_words = name_words(name.split(",", 1)[0])
    if not asked_words:
        return ()
    pages = {}
    for page in result.get("pages", []):
        title, description = page["title"], page.get("description") or ""
        if not WATER_TERMS.search(title + " " + description):
            continue
        if re.match(r"^(island|village|town|city|settlement|disambiguation)\b", description, re.I):
            continue
        title_words = name_words(title)
        is_similar = any(
            len(a) >= 5 and len(b) >= 5 and SequenceMatcher(None, a, b).ratio() >= 0.75
            for a in asked_words for b in title_words
        )
        if asked_words & title_words or is_similar:
            pages[page["id"]] = (title, description)
    if not pages:
        return ()
    result = wikipedia_json("/w/api.php", {
        "action": "query", "format": "json", "formatversion": 2,
        "pageids": "|".join(map(str, pages)), "prop": "coordinates",
        "coprimary": "primary", "colimit": "max",
    })
    hits = {entry["pageid"]: entry for entry in result.get("query", {}).get("pages", []) if "pageid" in entry}
    locations = []
    for page_id, (title, description) in pages.items():
        coords = hits.get(page_id, {}).get("coordinates", [])
        if not coords:
            continue
        lon, lat = float(coords[0]["lon"]), float(coords[0]["lat"])
        if -180 <= lon <= 180 and -85 <= lat <= 85:
            locations.append((title, description, lon, lat, page_id))
        if len(locations) == 4:
            break
    return tuple(locations)


def nearby_waterbodies(lon, lat, radius_m=2000):
    from deafrica_tools.waterbodies import get_waterbodies
    from pyproj import CRS
    from shapely.geometry import Point

    dy = radius_m / 110_000
    dx = dy / math.cos(math.radians(lat))
    bounds = (max(-180, lon - dx), lat - dy, min(180, lon + dx), lat + dy)
    bodies = get_waterbodies(bounds, crs="EPSG:4326")
    if bodies is None or bodies.empty:
        return []
    if "uid" not in bodies or bodies.crs is None:
        raise ValueError("The Waterbodies service did not return polygon IDs and coordinates.")

    local = CRS.from_proj4(f"+proj=aeqd +lat_0={lat} +lon_0={lon} +datum=WGS84 +units=m")
    bodies = bodies.to_crs(local)
    point = Point(0, 0)
    candidates = []
    for uid, geometry in zip(bodies["uid"], bodies.geometry):
        if not isinstance(uid, str) or not re.fullmatch(UID_PATTERN, uid):
            continue
        if geometry is None or geometry.is_empty or not geometry.is_valid or geometry.area <= 0:
            continue
        distance = float(geometry.distance(point))
        if distance <= radius_m:
            candidates.append((uid, distance, float(geometry.area / 1_000_000)))
    candidates.sort(key=lambda row: (row[1], -row[2], row[0]))
    return candidates[:3]


def waterbody_matches(name):
    clean = re.sub(r"[^\w]+", " ", name.casefold()).strip()
    if clean in {"ichkeul", "lake ichkeul", "lake ichkeul tunisia", "lac ichkeul", "lac ichkeul tunisie"}:
        return [{
            "name": DEFAULT_NAME, "uid": DEFAULT_UID,
            "source": "https://docs.digitalearthafrica.org/en/latest/sandbox/notebooks/Datasets/Water_Quality.html",
        }]
    if len(name) < 2 or len(name) > 150:
        raise ValueError("Enter a waterbody name, optionally followed by its country.")
    candidates = {}
    for title, description, lon, lat, page_id in named_locations(name):
        for uid, distance, area in nearby_waterbodies(lon, lat):
            if uid in candidates and candidates[uid]["distance_m"] <= distance:
                continue
            candidates[uid] = {
                "uid": uid, "name": title, "description": description, "distance_m": distance, "area_km2": area,
                "longitude": lon, "latitude": lat, "source": f"https://en.wikipedia.org/?curid={page_id}",
            }
    if not candidates:
        raise ValueError("No nearby DE Africa waterbody was found. Check the spelling, add the country, or use an ID from DE Africa Maps.")
    return sorted(candidates.values(), key=lambda row: row["distance_m"])


def match_label(row):
    return (
        f"{row['name']} | {row['uid']} | {row['latitude']:.4f}°, {row['longitude']:.4f}° | "
        f"{row['distance_m'] / 1000:.2f} km from polygon | {row['area_km2']:.2f} km²"
    )


def choose_waterbody(name):
    choices = waterbody_matches(name)
    if "distance_m" not in choices[0]:
        return choices[0]
    print("Possible matches from Wikipedia place coordinates and DE Africa Waterbodies")
    for number, row in enumerate(choices, start=1):
        print(f"{number}. {match_label(row)}")
        if row["description"]:
            print(f"   {row['description']}")
    choice = input("Choose the matching number, or press Enter to cancel: ").strip()
    if not choice:
        return None
    if not choice.isdecimal() or len(choice) > 2 or not 1 <= int(choice) <= len(choices):
        raise ValueError("Enter one of the displayed numbers. Rerun the cell to try again.")
    return choices[int(choice) - 1]


def analysis_area(uid, bounds=None):
    from deafrica_tools.waterbodies import get_waterbody
    from shapely.geometry import box
    from shapely.ops import unary_union

    waterbody = get_waterbody(uid)
    if waterbody is None or waterbody.empty or waterbody.crs is None:
        raise ValueError(f"No georeferenced Waterbodies polygon was found for {uid}.")
    if bounds is not None:
        west, south, east, north = map(float, bounds)
        if not (-180 <= west < east <= 180 and -85 <= south < north <= 85):
            raise ValueError("Use WGS84 coordinates in west south east north order.")
        cut = box(west, south, east, north)
        # Clip in the source WGS84 space, then use an equal-area CRS for comparing cells.
        clipped = waterbody.to_crs("EPSG:4326").geometry.intersection(cut)
        area = unary_union(clipped.to_crs("EPSG:6933"))
    else:
        area = unary_union(waterbody.to_crs("EPSG:6933").geometry)
    if area.is_empty or area.area <= 0:
        raise ValueError("The chosen box does not intersect the waterbody with positive area.")
    if not area.is_valid:
        raise ValueError("The Waterbodies polygon is invalid for raster masking.")
    return area


def grid_resolution(area):
    west, south, east, north = area.bounds
    width, height = east - west, north - south
    # Leave room for grid alignment at the boundaries and keep both years on the same grid.
    requested = max(
        width / TARGET_GRID_SIDE, height / TARGET_GRID_SIDE,
        math.sqrt(width * height / TARGET_GRID_CELLS),
    )
    return NATIVE_RESOLUTION_M * max(1, math.ceil(requested / NATIVE_RESOLUTION_M))


def annual_layers(dc, product, bands, year, bounds, resolution):
    west, south, east, north = bounds
    search = {
        "product": product, "x": (west, east), "y": (south, north), "crs": "EPSG:6933",
        "time": (f"{year}-01-01", f"{year}-12-31"),
    }
    matches = dc.find_datasets(limit=MAX_ANNUAL_DATASETS + 1, **search)
    if len(matches) > MAX_ANNUAL_DATASETS:
        raise ValueError(f"More than {MAX_ANNUAL_DATASETS:,} records matched {product} for {year}. Use a smaller box.")
    matches = [item for item in matches if item.center_time.year == year]
    records = [{"product": product, "year": year, "dataset_id": str(item.id)} for item in matches]
    if not matches:
        return None, records
    data = dc.load(
        datasets=matches, measurements=bands, output_crs="EPSG:6933",
        resolution=(-resolution, resolution), resampling="nearest",
        group_by="time", skip_broken_datasets=False,
        dask_chunks={"time": 1, "y": 256, "x": 256}, **search,
    )
    if not data.sizes.get("time") or any(band not in data for band in bands):
        return None, records
    if data.sizes["time"] != 1:
        raise ValueError(f"{product} returned multiple time slices for {year}. Check its annual index.")
    data = data.isel(time=0, drop=True).sortby("x").sortby("y", ascending=False)
    if not data.sizes.get("x") or not data.sizes.get("y"):
        return None, records
    if data.sizes["x"] * data.sizes["y"] > MAX_GRID_CELLS:
        raise ValueError("This raster exceeds the analysis grid limit. Use a smaller box.")
    return data.compute(), records


def layer_values(data, band):
    layer = data[band].transpose("y", "x")
    values = layer.values.astype(float, copy=True)
    if layer.attrs.get("nodata") is not None:
        values[values == float(layer.attrs["nodata"])] = np.nan
    values[~np.isfinite(values)] = np.nan
    return values


def make_mask(area, grid, resolution):
    from rasterio.features import geometry_mask
    from rasterio.transform import from_origin
    from shapely.geometry import mapping

    x, y = grid["x"].values, grid["y"].values
    half = resolution / 2
    extent = (x[0] - half, x[-1] + half, y[-1] - half, y[0] + half)
    mask = geometry_mask(
        [mapping(area)], out_shape=(y.size, x.size),
        transform=from_origin(extent[0], extent[3], resolution, resolution),
        all_touched=False, invert=True,
    )
    return mask, extent


def water_evidence(mask, before, after, clear_before, clear_after):
    min_clear = RULES["min_clear_observations_each_year"]
    min_water = RULES["min_water_frequency_pct"] / 100
    paired = mask & (clear_before >= min_clear) & (clear_after >= min_clear)
    paired &= np.isfinite(before) & np.isfinite(after) & (before >= 0) & (before <= 1)
    paired &= (after >= 0) & (after <= 1)
    coverage = 100.0 * paired.sum() / mask.sum()
    reference_wet = paired & (before >= min_water)
    common_wet = reference_wet & (after >= min_water)
    change = np.where(reference_wet, 100.0 * (after - before), np.nan)
    count = int(reference_wet.sum())
    decline_share = float(100.0 * np.mean(change[reference_wet] <= -RULES["frequency_drop_pp"] + 1e-5)) if count else None
    usable = coverage >= RULES["min_wofs_coverage_pct"] and count >= RULES["min_paired_pixels"]
    flag = decline_share >= RULES["affected_reference_area_pct"] if usable else None
    row = {
        "indicator": "WOfS water detection frequency", "paired_coverage_pct": float(coverage),
        "baseline": float(100.0 * before[reference_wet].mean()) if count else None,
        "target": float(100.0 * after[reference_wet].mean()) if count else None,
        "change": decline_share, "change_units": "% of reference-wet cells with a ≥20-point drop",
        "paired_pixels": count, "flag": flag,
    }
    return row, change, common_wet


def quality_evidence(common_wet, before, after, band, wofs_usable):
    paired = common_wet & np.isfinite(before) & np.isfinite(after) & (before >= 0) & (after >= 0)
    count = int(paired.sum())
    coverage = float(100.0 * count / common_wet.sum()) if common_wet.any() else 0.0
    baseline = float(np.median(before[paired])) if count else None
    target = float(np.median(after[paired])) if count else None
    change = 100.0 * (target - baseline) / baseline if baseline and baseline > 0 else None
    usable = (
        wofs_usable and count >= RULES["min_paired_pixels"]
        and coverage >= RULES["min_quality_coverage_pct"] and change is not None
    )
    row = {
        "indicator": BANDS[band], "paired_coverage_pct": coverage,
        "baseline": baseline, "target": target, "change": change,
        "change_units": "% change in paired-pixel median",
        "paired_pixels": count, "flag": change >= RULES["quality_median_increase_pct"] if usable else None,
    }
    return row, np.where(paired, after - before, np.nan)


def missing_row(label):
    return {
        "indicator": label, "paired_coverage_pct": None, "baseline": None, "target": None,
        "change": None, "change_units": None, "paired_pixels": 0, "flag": None,
    }


def recommendation(rows):
    water_flag = rows[0]["flag"]
    quality_flags = [row["flag"] for row in rows[1:]]
    if water_flag and any(quality_flags):
        return "Prioritise a field visit", "Check water levels and collect water-quality samples."
    if any(quality_flags):
        return "Prioritise water-quality sampling", "Sample affected areas and check possible local drivers."
    if water_flag:
        return "Investigate water extent", "Check seasonal imagery, water levels and local records."
    if water_flag is None or any(flag is None for flag in quality_flags):
        return "Insufficient evidence", "Check coverage or try a year pair that both products cover."
    return "Routine monitoring", "Repeat the comparison after new annual data become available."


def evidence_map(maps, extent, years):
    if not maps:
        return None
    fig, axes = plt.subplots(1, len(maps), figsize=(5 * len(maps), 4.6), squeeze=False, layout="constrained")
    for ax, (name, values, units, palette) in zip(axes.flat, maps):
        finite = np.abs(values[np.isfinite(values)])
        scale = max(float(np.quantile(finite, 0.98)), 1e-9) if finite.size else 1.0
        image = ax.imshow(values, extent=extent, origin="upper", cmap=palette,
                          vmin=-scale, vmax=scale, interpolation="nearest")
        ax.set_title(name)
        ax.set_xlabel("Easting (m)")
        ax.set_ylabel("Northing (m)")
        ax.ticklabel_format(style="plain", useOffset=False)
        fig.colorbar(image, ax=ax, shrink=0.8, label=units)
    fig.suptitle(f"Waterbody change | {years[0]} to {years[1]}")
    return fig


def assess(uid=DEFAULT_UID, years=DEFAULT_YEARS, bounds=None, *, dc=None):
    uid = uid.strip().lower()
    if not re.fullmatch(UID_PATTERN, uid):
        raise ValueError("Enter a Waterbodies geohash such as snwg7u50bd.")
    years = tuple(years)
    if len(years) != 2 or not 2000 <= years[0] < years[1] < date.today().year:
        raise ValueError("Enter two completed years from 2000 onward, with the earlier year first.")
    area = analysis_area(uid, bounds)
    resolution = grid_resolution(area)
    if dc is None:
        from datacube import Datacube

        dc = Datacube(app="deafrica-water-decision")

    rows = [missing_row("WOfS water detection frequency"), *[missing_row(label) for label in BANDS.values()]]
    notes = []
    if resolution > NATIVE_RESOLUTION_M:
        notes.append(
            f"The analysis samples the selected area on a {resolution:,} m grid. "
            "A smaller study area can show finer shoreline detail."
        )
    records = []
    maps = []
    extent = None
    for product, bands in ((WOFS, ["frequency", "count_clear"]), (WQMS, list(BANDS))):
        if dc.index.products.get_by_name(product) is None:
            notes.append(f"{product} is unavailable in the connected index.")
            if product == WOFS:
                break
            continue
        grids = []
        for year in years:
            grid, sources = annual_layers(dc, product, bands, year, area.bounds, resolution)
            grids.append(grid)
            records.extend(sources)
            if grid is None:
                notes.append(f"No {product} raster was returned for {year}.")
        if any(grid is None for grid in grids):
            if product == WOFS:
                break
            continue

        before, after = grids
        if product == WOFS:
            reference = before
        if not all(
            np.array_equal(reference[dim].values, grid[dim].values)
            for grid in grids for dim in ("x", "y")
        ):
            raise ValueError(f"The {product} and reference raster grids do not align.")
        if product == WOFS:
            mask, extent = make_mask(area, reference, resolution)
            if not mask.any():
                notes.append("No raster cell centres fell within the waterbody.")
                break
            rows[0], raster, common_wet = water_evidence(
                mask, layer_values(before, "frequency"), layer_values(after, "frequency"),
                layer_values(before, "count_clear"), layer_values(after, "count_clear"),
            )
            if np.isfinite(raster).any():
                maps.append(("Water detection frequency", raster, "Percentage points", "RdBu"))
            if not common_wet.any():
                notes.append("No adequately observed pixels met the water-frequency rule in both years.")
                break
        else:
            for position, band in enumerate(BANDS, start=1):
                rows[position], raster = quality_evidence(
                    common_wet, layer_values(before, band), layer_values(after, band), band,
                    wofs_usable=rows[0]["flag"] is not None,
                )
                if np.isfinite(raster).any():
                    maps.append((BANDS[band], raster, "Change in product units", "RdBu_r"))

    decision, action = recommendation(rows)
    return {
        "waterbody_id": uid, "years": years, "clip_bbox_wgs84": bounds, "grid_resolution_m": resolution,
        "decision": decision, "action": action, "evidence": rows, "notes": notes,
        "sources": records, "figure": evidence_map(maps, extent, years),
    }


def show_result(result):
    years = result["years"]
    if "name_lookup" in result:
        print(result["name_lookup"]["name"])
    print(f"Waterbody {result['waterbody_id']} | {years[0]} to {years[1]} | {result['grid_resolution_m']} m grid")
    print(f"{result['decision']}\n{result['action']}")
    for note in result["notes"]:
        print(note)
    table = pd.DataFrame(result["evidence"])
    table["status"] = table.pop("flag").map({True: "Flagged", False: "Below threshold"}).fillna("Insufficient evidence")
    table = table.rename(columns={"baseline": str(years[0]), "target": str(years[1])}).round(2)
    table = table.rename(columns={"paired_coverage_pct": "paired coverage (%)", "change_units": "change measured as",
                                  "paired_pixels": "pixels compared"})
    display(table)
    figure = result["figure"]
    if figure is not None:
        display(figure)
        plt.close(figure)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    folder = Path("deafrica_water_results") / f"{stamp}_{result['waterbody_id']}"
    folder.mkdir(parents=True, exist_ok=False)
    summary = {key: value for key, value in result.items() if key not in {"figure", "sources"}}
    summary["screening_thresholds"] = RULES
    (folder / "decision.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    table.to_csv(folder / "evidence.csv", index=False)
    pd.DataFrame(result["sources"], columns=["product", "year", "dataset_id"]).to_csv(
        folder / "source_datasets.csv", index=False,
    )
    if figure is not None:
        figure.savefig(folder / "change_map.png", dpi=160)
    print(f"Saved results in {folder}")


def english_request(sentence):
    years = tuple(map(int, re.findall(YEAR, sentence)))
    if len(years) != 2:
        raise ValueError("Include two years and one waterbody. For example: " + EXAMPLE_QUESTION)

    place = DATE_SPAN.sub(" ", sentence)
    place = re.sub(r"\s+", " ", place).strip(" ,.;?!")
    for marker in re.finditer(r"\b(?:at|in|of|around|near|for|on|about|to)\s+(?:the\s+)?", place, re.I):
        # Preserve place names with a preposition, such as Lake of the Stars.
        if WATER_TERMS.search(place[:marker.start()]):
            break
        place = place[marker.end():]
        break
    place = QUESTION_START.sub("", place, count=1)
    place = re.sub(r"(?:'s|’s)\s+(?:water quality|water extent|water levels?)\b.*$", "", place, flags=re.I)
    place = re.split(
        r"\s+(?:change(?:d|s)?|differ(?:ed|s)?|look(?:ed|s)?|improve(?:d|s)?|"
        r"worsen(?:ed|s)?|increase(?:d|s)?|decrease(?:d|s)?|shrink|expand(?:ed|s)?|"
        r"dry out|get|become|compared|please)\b",
        place, maxsplit=1, flags=re.I,
    )[0].strip(" ,.;?!")
    if not place or not name_words(place) or re.fullmatch(r"(?:water )?(?:quality|extent|levels?)", place, re.I):
        raise ValueError("Include the waterbody name. For example: " + EXAMPLE_QUESTION)
    places = re.split(r"\s+(?:and|or|versus|vs\.?)\s+", place, flags=re.I)
    if sum(bool(WATER_TERMS.search(part)) for part in places) > 1:
        raise ValueError("Compare one waterbody at a time. Enter the name and two years.")
    return place, years


def parse_request(request):
    request = request.strip()
    if len(request) > 350:
        raise ValueError("Enter one short question with a waterbody and two years.")
    name, separator, tail = request.partition("|")
    years, bounds = DEFAULT_YEARS, None
    if not separator:
        dated_name = re.fullmatch(r"(.+?),\s*([0-9]{4})\s*,\s*([0-9]{4})[.?!]?", name)
        legacy = re.fullmatch(rf"({UID_PATTERN})\s+(\d{{4}}\s+\d{{4}}(?:\s+.+)?)", name, flags=re.I)
        if dated_name:
            name, reference, target = dated_name.groups()
            if QUESTION_WORD.match(name):
                name, years = english_request(f"{name} in {reference} and {target}")
            else:
                tail = f"{reference} {target}"
        elif legacy:
            name, tail = legacy.groups()
        elif re.search(YEAR, name) or QUESTION_WORD.match(name):
            name, years = english_request(name)

    fields = tail.split()
    if len(fields) not in {0, 2, 6}:
        raise ValueError("After |, enter two years and optionally west south east north.")
    if fields:
        years = tuple(map(int, fields[:2]))
    if len(fields) == 6:
        bounds = list(map(float, fields[2:]))
    if not 2000 <= years[0] < years[1] < date.today().year:
        raise ValueError("Enter two completed years from 2000 onward, with the earlier year first.")
    return name.strip() or DEFAULT_NAME, years, bounds


def entered_uid(name):
    uid = name.lower()
    if uid.startswith("id:"):
        return uid[3:].strip()
    if re.fullmatch(UID_PATTERN, uid) and any(character.isdigit() for character in uid):
        return uid
    return None


def run_assessment(uid, years, bounds, match=None):
    if match is not None:
        uid = match["uid"]
        print(f"Selected {match['name']} | DE Africa ID {uid}")
    print(f"Comparing {years[0]} and {years[1]}.")
    result = assess(uid, years, bounds)
    if match is not None:
        result["name_lookup"] = match
    show_result(result)


def launch():
    """Ask the question through standard Jupyter input."""
    try:
        request = input("Ask a waterbody question [Enter for Lake Ichkeul, 2019 and 2023]: ")
        name, years, bounds = parse_request(request)
        uid = entered_uid(name)
        match = None
        if uid is None:
            match = choose_waterbody(name)
            if match is None:
                print("Lookup cancelled.")
                return
        run_assessment(uid, years, bounds, match)
    except (ValueError, ImportError) as error:
        print(f"Could not run the assessment. {error}")


def launch_interface(*, widgets=True):
    """Show a question box and Send button, or use the standard text prompt."""
    if not widgets:
        launch()
        return
    try:
        import ipywidgets as ui
    except ImportError:
        launch()
        return

    question = ui.Textarea(
        placeholder=EXAMPLE_QUESTION,
        description="Question",
        rows=3,
        layout=ui.Layout(width="100%", max_width="740px"),
    )
    send = ui.Button(description="Send", button_style="primary")
    choices = ui.Dropdown(
        description="Waterbody",
        layout=ui.Layout(display="none", width="100%", max_width="740px"),
    )
    output = ui.Output()
    pending = None

    def reset(_change=None):
        nonlocal pending
        pending = None
        choices.layout.display = "none"
        send.description = "Send"

    def send_question():
        nonlocal pending
        if pending is not None:
            if choices.value is None:
                print("Choose a waterbody, then select Run comparison.")
                return
            years, bounds, matches = pending
            match = matches[choices.value]
            reset()
            run_assessment(None, years, bounds, match)
            return
        if not question.value.strip():
            print("Type a question before selecting Send. For example: " + EXAMPLE_QUESTION)
            return
        name, years, bounds = parse_request(question.value)
        uid = entered_uid(name)
        if uid is not None:
            run_assessment(uid, years, bounds)
            return
        matches = waterbody_matches(name)
        if "distance_m" not in matches[0]:
            run_assessment(None, years, bounds, matches[0])
            return
        pending = years, bounds, matches
        choices.options = [("Choose the matching waterbody…", None)] + [
            (match_label(match), index) for index, match in enumerate(matches)
        ]
        choices.value = None
        choices.layout.display = ""
        send.description = "Run comparison"
        print(f"Confirm the polygon for {name} before comparing {years[0]} and {years[1]}.")

    def submit(_button):
        send.disabled = True
        output.clear_output(wait=True)
        try:
            with output:
                try:
                    send_question()
                except (ValueError, ImportError) as error:
                    print(f"Could not run the assessment. {error}")
        finally:
            send.disabled = False

    question.observe(reset, names="value")
    send.on_click(submit)
    display(ui.VBox([question, choices, send, output]))
