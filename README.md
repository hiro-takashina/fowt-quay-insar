# Inputs for the WES quay monitoring paper

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25819903.svg)](https://doi.org/10.5281/zenodo.25819903)

```
0_install/      conda environments (insar, s1burst) and the StaMPS build
1_input/        download_bursts.py (ASF) -> isce/ (ISCE2 topsStack)
2_stamps/       StaMPS parameters and export
3_sarvey/       miaplpy/ (phase linking) -> mintpy/ (crop) -> sarvey/
4_egms/         EGMS reference products for the benchmark cases
util/           study-area mask for StaMPS, SARvey export, backscatter, spatial SD;
                figures/ holds the paper's figure scripts
visualization.ipynb
```

Every processing folder has one subfolder per case and one file per track:

| Case | Tracks | Stacks |
|---|---|---|
| `pln_benchmark` | T132 | Port-la-Nouvelle, T132 ascending, 11 Dec 2020 to 27 Nov 2025, reference 5 Jun 2023 |
| `ferrol_benchmark` | T147 | Ferrol, T147 ascending, 6 Dec 2020 to 28 Nov 2025, reference 6 Jun 2023 |
| `pln_monitoring` | T132, T37 | Port-la-Nouvelle, T132 ascending and T37 descending, 1 Jan 2025 to 30 Jun 2026, reference 28 Oct 2025 (T132) and 3 Nov 2025 (T37) |
| `ferrol_monitoring` | T147, T125 | Ferrol, T147 ascending and T125 descending, 15 Jan 2019 to 31 Oct 2020, reference 6 Dec 2019 (T147) and 5 Dec 2019 (T125) |

0. `bash 0_install/install.sh` creates the conda environments (`LOCK=1` for the pinned versions);
   `bash 0_install/stamps/install_stamps.sh` builds StaMPS and triangle; `bash 0_install/check_env.sh` checks both.
1. `1_input/download_bursts.py <case>` downloads the Sentinel-1 bursts; `1_input/isce/<case>/stackSentinel_<track>.sh`
   builds the ISCE2 2.6.5 stack from the SAFEs (burst2safe). `dates_<track>.txt` beside it lists the acquisition dates
   used in the paper.
2. `2_stamps/<case>/input_file_<track>`: input of `make_single_reference_stack_isce`, `isce2stamps` and `mt_prep_isce`.
   `2_stamps/<case>/stamps_parms_<...>.m`: StaMPS 4.0b6 parameters, with the study-area mask, candidate
   selection and export in the header; `2_stamps/stamps_export.m` writes the CSVs.
3. `3_sarvey/miaplpy/<case>/miaplpyApp_<track>.cfg` (MiaplPy 0.2.1), `3_sarvey/mintpy/<case>/subset_<track>.sh`
   (crop to the 125 x 500 pixel study area) and `3_sarvey/sarvey/<case>/config_<...>.json` (SARvey 1.3.0,
   `sarvey -f <config> 0 4`); `util/sarvey_export_csv.py` writes the CSVs.
4. `4_egms/fetch_egms.py <key>` downloads EGMS L2a 2020-2025 for PLN T132 and Ferrol T147.

`visualization.ipynb` draws Figs. 7, 9, 10, 12 and 13 of the paper with the scripts in `util/figures/7_figures/`.
`bash util/figures/tools/collect_data.sh <02_InSAR root>` copies the products they read into `data/`; Figs. 7,
10, 12 and 13 also need the cropped stacks, SARvey inputs and EGMS extracts under `$WES_WORK` (default `/home/hiro/data`).
The input stacks and products are not in this repository.

## License

MIT, see `LICENSE`.
