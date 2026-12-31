#!/usr/bin/env python3
"""
Site definitions for the floating-wind assembly quay study.

Every geographic and calendar fact the study depends on lives here, in one
place, so that a wrong coordinate or a mis-remembered campaign date is a
one-line fix rather than a hunt through scripts.

READ THIS BEFORE TRUSTING ANY AOI
---------------------------------
The `aoi` boxes below are *provisional port-scale envelopes*, wide enough to
guarantee that a Sentinel track crossing them really covers the berth. They
are NOT the berth polygons. Defining the actual berth polygon per site is a
WP0 deliverable and needs visual confirmation against imagery, because:

  - Port-La Nouvelle: the Eolic Terminal is a purpose-built 250 m quay on
    reclaimed ground finished ~2022, so its outline does not appear in older
    basemaps or OSM extracts predating the works.
  - Rotterdam: the specific berth used for Kincardine turbine integration is
    NOT identified yet. The box below is a Maasvlakte envelope and is the
    weakest coordinate in this file. Treat every Rotterdam number as
    unverified until the berth is pinned.
  - Ferrol / Fene: Navantia operates both a dry dock and quays here, and
    foundation fabrication (in dock) is a different loading regime from
    quayside integration. The box covers both; the polygon must not.

`berth_point` is used for track discovery rather than the polygon: if a
Sentinel path covers the point it covers the berth, which avoids admitting
tracks that only clip an AOI corner.

CAMPAIGN DATES are bracketed deliberately wide. The basis for each is given
in `campaign_basis`; where a date is inferred rather than reported it says so.
"""
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Campaign:
    label: str
    start: str          # ISO date, inclusive
    end: str            # ISO date, inclusive
    basis: str          # where the dates come from, and how firm they are


@dataclass(frozen=True)
class Site:
    key: str
    name: str
    role: str                       # "benchmark" | "application"
    aoi: tuple                      # (lon_min, lat_min, lon_max, lat_max)
    berth_point: tuple              # (lon, lat) -- used for track discovery
    stack_start: str
    stack_end: str
    campaigns: list
    egms_covered: bool              # by the 2019-2023 release, available now
    coord_confidence: str           # "provisional" | "confirmed"
    notes: str = ""

    @property
    def aoi_wkt(self) -> str:
        lo_x, lo_y, hi_x, hi_y = self.aoi
        return (f"POLYGON(({lo_x} {lo_y},{hi_x} {lo_y},"
                f"{hi_x} {hi_y},{lo_x} {hi_y},{lo_x} {lo_y}))")

    @property
    def point_wkt(self) -> str:
        return f"POINT({self.berth_point[0]} {self.berth_point[1]})"


SITES = {
    "port_la_nouvelle": Site(
        key="port_la_nouvelle",
        name="Port-La Nouvelle",
        role="application",
        # Derived 2026-08-26 by differencing clear S2 scenes from 2022-08-20 and
        # 2025-08-11 and taking the centroid of change restricted to the port
        # quadrant. The unrestricted centroid lands in farmland 1.8 km SW --
        # seasonal agriculture and salt pans outweigh the construction, so any
        # change detection here MUST be spatially restricted before its centroid
        # means anything. The change blob is a wedge of new reclaimed land on the
        # south side of the channel that did not exist in 2022.
        aoi=(3.035, 43.005, 3.088, 43.038),
        berth_point=(3.0615, 43.0177),
        # Quay available to receive EFGL/EolMed from 2022; earlier acquisitions
        # image a construction site, not a quay, so the DOWNLOAD starts there.
        #
        # The PROCESSED stack starts later. 2022 is when the terminal opened,
        # not when it stopped changing: the S2 water-asymmetry test over
        # 2024-06 -> 2026-06 is one-sided (1.13% vs 10.32%), i.e. ~41 ha of new
        # surface after opening. PSI keeps only pixels coherent across the whole
        # stack, so reclamation carried at the front disqualifies berth pixels
        # outright. The stack window lives in isce_setup_stack.sh (STARTDATE,
        # currently 2025-01-01) so alternative windows can be compared without
        # re-downloading.
        # EXTENDED 2026-09-08 from 2022-01-01. The InSAR-analysis-plan table
        # asks for a PLN 2019-2023 validation case against EGMS, and EGMS's
        # 2019-2023 release starts 2019-01. Downloading from 2019 does NOT
        # change what the campaign stack processes: the processed window still
        # lives in isce_setup_stack.sh (STARTDATE), so the 2025-2026 assembly
        # stack is unaffected. The 2022 caveat below still applies to any
        # stack whose window starts before the terminal opened.
        stack_start="2019-01-01",
        stack_end="2026-08-31",
        campaigns=[
            Campaign(
                label="EFGL turbine integration (3 x 10 MW)",
                start="2025-06-01",
                end="2025-09-05",
                basis=("First turbine assembled 2025-06-10, third and final "
                       "reported assembled by 2025-08-19. Confirmed in S2: the "
                       "basin is empty through 2025-05-31, first objects appear "
                       "at the quay 2025-06-15, quay surface darkens mid-July."),
            ),
            Campaign(
                label="EolMed turbine integration (3 x Vestas V164-10 MW)",
                start="2025-09-06",
                end="2026-01-31",
                basis=("Reported under assembly at Port-La Nouvelle October 2025; "
                       "first EolMed turbine departed for the field 2025-12-10. "
                       "Confirmed in S2: two ring-shaped floats sit in the basin "
                       "from 2025-09-18 through 2025-11-29, gone by 2026-01-11."),
            ),
        ],
        egms_covered=False,
        coord_confidence="imagery-derived; berth polygon still owed",
        notes=("EGMS 2019-2023 does NOT cover either campaign, but it DOES cover "
               "2022-2023 here, which is post-quay-completion and pre-campaign. "
               "That overlap is the validation window: same site, same pixels, "
               "same processing, against an independent product, with the fresh "
               "reclamation's consolidation as the signal being compared. "
               "Validating on the overlap and then applying the checked chain to "
               "2025-2026 is stronger than validating at a different port and "
               "assuming the result transfers. "
               "No floating wind work happened here before 2025: the terminal was "
               "only ready from 2022, WindFloat foundations were fabricated at "
               "Eiffage Metal's Fos-sur-Mer yard and wet-towed in for integration "
               "only, and the first turbine was assembled 2025-06-10. "
               "A further extension with a new heavy quay is under construction "
               "during 2026, and S2 shows heavy laydown returning in March 2026, "
               "so the post-2026 tail is hard to attribute."),
    ),

    "rotterdam": Site(
        key="rotterdam",
        name="Rotterdam",
        role="benchmark",
        # BERTH UNKNOWN. Do not trust this coordinate: it is the port centroid,
        # kept only so the acquisition tooling runs. Three attempts failed --
        # two hand-estimates (a container terminal, then a chemical plant) and
        # one geocode of "Sif Maasvlakte 2", which was chased because a search
        # engine summarised a source as saying the turbines were built at Sif's
        # quay. Fetching that source directly shows it says no such thing: it
        # says only "a sinking location in the port of Rotterdam, where we do
        # the float-off". No public source consulted -- Boskalis' own interview,
        # the trade press, Dutch-language coverage -- names the assembly quay.
        aoi=(3.980, 51.920, 4.120, 52.000),
        berth_point=(4.050, 51.955),
        stack_start="2019-01-01",
        stack_end="2022-12-31",
        campaigns=[
            Campaign(
                label="Kincardine turbine integration",
                start="2020-10-01",
                end="2021-12-31",
                basis=("First Kincardine foundation arrived Rotterdam "
                       "2020-10-15 after leaving Fene 2020-10-07; first turbine "
                       "towed to site December 2020, remaining units through "
                       "2021. Per-unit quay occupancy NOT confirmed."),
            ),
        ],
        egms_covered=True,
        coord_confidence="UNKNOWN -- port centroid placeholder only",
        notes=("RECOMMENDED DROP. The event is real and well dated (Kincardine "
               "phase 2: five MHI Vestas 9.525 MW on Principle Power WindFloat, "
               "floats from Ferrol, first unit towed out 2020-12-08, last "
               "installed July 2021) and it sits inside EGMS 2019-2023. But "
               "three things count against it. "
               "(1) The assembly quay is not publicly documented, and 75 S2 "
               "scenes across the window turned up no floater and no turbine "
               "shadow anywhere searched. "
               "(2) Detection is intrinsically harder here than at Port-La "
               "Nouvelle: port water is turbid, ~48 DN against ~72 for land in "
               "TCI, so a 5-pixel platform has little contrast to work with, "
               "where the Mediterranean gave near-black water. "
               "(3) Reference-frame problem: the surrounding Maasvlakte is "
               "reclaimed land that is itself subsiding, so 'stable "
               "surroundings' cannot be assumed for the PS reference. "
               "Its role -- an EGMS-covered heavy-lift event for validating "
               "event detection -- is already filled by Ferrol Outer Port, "
               "which has a known quay and visible objects. Dropping this site "
               "removes a third of the processing and the project's weakest "
               "coordinate at the same time. "
               "If it is ever revived: a moored float persists at one spot for "
               "weeks while ships do not, so a port-wide recurrence scan for "
               "bright objects on water is the way to find the quay. That needs "
               "the NIR or SCL band for a usable water mask; RGB alone does not "
               "separate turbid water from land here."),
    ),

    "ferrol_fene": Site(
        key="ferrol_fene",
        name="Ferrol Outer Port",
        role="benchmark",
        # CORRECTED 2026-08-26. The first coordinate pointed at the Fene
        # shipyard up the estuary, which is where the floats were FABRICATED.
        # The quayside turbine integration -- the heavy lift this study is
        # about -- happened at the Outer Port (Puerto Exterior, Cabo Prionino),
        # ~13 km west, after each float was wet-towed round. Confirmed in S2:
        # the L-shaped outer quay is clearly imaged and carries orange objects
        # on 2019-09-12 and 2019-10-10 that are absent on 2019-09-02.
        # CORRECTED AGAIN 2026-08-26. The eyeballed point (-8.3275, 43.4587)
        # was 296 m offshore, in the harbour basin, which produced a spurious
        # "zero EGMS points within 250 m" until the point cloud was plotted
        # over imagery. This value is the centroid of EGMS measurement points
        # within 600 m of that marker, i.e. snapped to the structure by the
        # data rather than by eye. Lesson: an empty prescreen result is a
        # coordinate bug until proven otherwise.
        aoi=(-8.345, 43.448, -8.312, 43.470),
        berth_point=(-8.33174, 43.45919),
        stack_start="2018-01-01",
        # EXTENDED 2026-09-07 from 2021-12-31 to cover EGMS. Ferrol is the
        # benchmark site, and a benchmark is only useful over the window the
        # reference product spans. The EGMS L3 series here
        # (validation_benchmarks/egms/data/ferrol_fene_egms_T147_IW2_r2000.csv)
        # runs 2019-01-04 to 2023-12-27; the old stack ended 2021-12-25, so
        # two of the five EGMS years had nothing to compare against and the
        # velocities were fitted over different intervals. End date is past
        # the last EGMS epoch so the comparison is bounded by EGMS, not by us.
        stack_end="2024-01-31",
        campaigns=[
            Campaign(
                label="WindFloat Atlantic turbine integration (3 x MHI Vestas 8.4 MW)",
                start="2019-06-15",
                end="2020-05-24",
                basis=("Float towed from Fene to the Outer Port by end June 2019; "
                       "turbine installation atop the platform began July 2019; "
                       "first completed unit sailed for Viana do Castelo October "
                       "2019, second followed. Per-unit quay dates NOT confirmed. "
                       "End moved from 2019-12-31 to 2020-05-24 (user, 2026-12-04): "
                       "the third unit was assembled at Ferrol in spring 2020 and "
                       "the last platform left on 2020-05-24 (Repsol press release "
                       "of that date)."),
            ),
        ],
        egms_covered=True,
        coord_confidence="imagery-derived; berth polygon still owed",
        notes=("THE STRONGEST VALIDATION SITE. Quayside heavy lift, fully inside "
               "EGMS 2019-2023 coverage, so event detection itself can be "
               "validated here rather than only the processing chain. "
               "Do not confuse with Fene (43.465, -8.17): fabrication there is "
               "largely in-dock and is a different loading regime. "
               "Galicia is cloudy -- the 2019 S2 record thins badly before "
               "September, so the July start of integration may not be "
               "optically observable."),
    ),

    "alesund": Site(
        key="alesund",
        name="Alesund Quay",
        role="benchmark",
        # NGU InSAR Norway / EGMS validation site. The quay wall at Alesund
        # moves ~45 mm/yr horizontally westward (-45.1 +/- 0.4 mm/yr EW,
        # +2.8 +/- 0.3 mm/yr vertical). Not a floating-wind assembly campaign;
        # it is the independent-product benchmark for the processing chain.
        # bbox and point from fetch_alesund_ngu.sh / burst_coverage.py:
        # quay envelope around 6.1558, 62.4692.
        aoi=(6.134, 62.460, 6.177, 62.478),
        berth_point=(6.1558, 62.4692),
        # Sentinel-1 / InSAR Norway era. AWS L2A archive thins badly before
        # ~2017 at this latitude, so early scenes may be sparse or absent.
        stack_start="2015-01-01",
        stack_end="2024-12-31",
        campaigns=[
            Campaign(
                label="InSAR Norway / EGMS benchmark window (no assembly campaign)",
                start="2015-01-01",
                end="2024-12-31",
                basis=("Not an assembly operation. Window matches the NGU InSAR "
                       "Norway 2025-release coverage used for benchmark "
                       "validation of the quay displacement signal."),
            ),
        ],
        egms_covered=True,
        coord_confidence="confirmed (NGU product quay wall)",
        notes=("Validation-only. Included in the S2 acquisition set so the quay "
               "wall and any dredging / construction on the mole can be placed "
               "on the same optical timeline as the other sites."),
    ),

    "masjed_soleyman": Site(
        key="masjed_soleyman",
        name="Masjed Soleyman Dam",
        role="benchmark",
        # SARvey reference case, added 2026-10-19. Not a port: the rock-fill dam
        # used by the SARvey developers' own tutorial (luhipi/sarvey-tutorials,
        # SARvey_tutorial_01). Their published input stack (Zenodo
        # 10.5281/zenodo.21006649, GAMMA-coregistered, 100 x 500 px) spans
        # lat 32.0202-32.0358, lon 49.3852-49.4057. Rebuilding it with our ISCE2
        # topsStack chain and running SARvey with the tutorial settings checks our
        # coregistration against an independent one on a case with published
        # inputs. Burst 108_230713_IW1, track 108 descending, 292 dates
        # 2015-01-05..2022-03-17; the tutorial uses 291 (no 20170223).
        aoi=(49.385, 32.020, 49.406, 32.036),
        berth_point=(49.396, 32.028),
        stack_start="2015-01-01",
        stack_end="2022-03-31",
        campaigns=[
            Campaign(
                label="SARvey tutorial window (no assembly campaign)",
                start="2015-01-05",
                end="2022-03-17",
                basis="Date span of the published tutorial slcStack.h5.",
            ),
        ],
        egms_covered=False,
        coord_confidence="confirmed (tutorial geometryRadar.h5 extent)",
        notes="Processing-chain reference only; not part of the quay study.",
    ),
}


# Sentinel-1 constellation transitions, for annotating timelines and for
# splitting per-track repeat-interval statistics into comparable eras.
# The 2025 entry is the open question this whole script exists to settle:
# whether S1A and S1C were actually 180-degree phased is not something the
# mission documentation states plainly, so it gets measured, not assumed.
S1_ERAS = [
    ("2014-04-03", "2021-12-23", "S1A + S1B, 6-day"),
    ("2021-12-23", "2025-03-26", "S1A only, 12-day"),
    ("2025-03-26", "2026-06-24", "S1A + S1C, phasing UNVERIFIED"),
    ("2026-06-24", "2030-01-01", "S1C + S1D, 6-day"),
]

# Sentinel-2: S2A was granted a one-year extension and resumed observations
# 2025-03-13 in an orbit 36 degrees from S2B, giving a three-satellite
# constellation until 2026-03-13. That window covers the Port-La Nouvelle
# campaign, so optical sampled it more densely than radar did.
S2_ERAS = [
    ("2017-07-01", "2025-03-13", "S2A + S2B, 5-day"),
    ("2025-03-13", "2026-03-13", "S2A + S2B + S2C, ~2.5-3 day"),
    ("2026-03-13", "2030-01-01", "S2B + S2C, 5-day"),
]


def get(keys=None):
    """Return the requested sites, or all of them in declaration order."""
    if not keys:
        return list(SITES.values())
    missing = [k for k in keys if k not in SITES]
    if missing:
        raise KeyError(f"unknown site(s): {missing}. known: {list(SITES)}")
    return [SITES[k] for k in keys]
