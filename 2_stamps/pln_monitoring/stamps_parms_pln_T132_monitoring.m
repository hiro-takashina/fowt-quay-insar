% StaMPS parameters, pln T132 monitoring (StaMPS 4.0b6, ISCE2 topsStack input).
%
% 0. Study area (125 x 500 px): rows 751-875, columns 14443-14942 of the full ISCE grid (inclusive).
%      python util/make_stamps_mask.py <stack>/merged/geom_reference/lat.rdr.full 751 875 14443 14942 aoi_mask.bin
%    and set its path in input_file (input_file_T132).
% 1. Candidate selection, in the INSAR_<reference date> directory:
%      mt_prep_isce 0.4 1 1 50 50        (amplitude dispersion 0.4, one patch)
% 2. In MATLAB, in the same directory: run this file, then stamps(1,8).
% 3. Export with 2_stamps/stamps_export.m, as ps_plot('v-d'): DEM error removed; no APS, no SCN,
%    no orbital ramp removed:
%      setenv('STAMPS_EXPORT_NO_DERAMP','1'); setenv('STAMPS_EXPORT_NO_SCN','1'); stamps_export('export')
%    Before exporting, reference to a 150 m circle on stable ground:
%      setparm('ref_centre_lonlat', [3.05748 43.013439]); setparm('ref_radius', 150);
% Note: 20250501 removed from the stack before mt_prep_isce (decorrelated scene); SARvey: excluded at the MiaplPy load.

% values of the final run (parms.mat); heading, lambda and the processor are read from the data
setparm('clap_alpha', 1);
setparm('clap_beta', 0.3);
setparm('clap_low_pass_wavelength', 800);
setparm('clap_win', 32);
setparm('density_rand', 20);
setparm('drop_ifg_index', []);
setparm('filter_grid_size', 40);
setparm('filter_weighting', 'P-square');
setparm('gamma_change_convergence', 0.005);
setparm('gamma_max_iterations', 3);
setparm('gamma_stdev_reject', 0);
setparm('lonlat_offset', [0 0]);
setparm('max_topo_err', 20);
setparm('merge_resample_size', 0);
setparm('merge_standard_dev', inf);
setparm('n_cores', 1);
setparm('percent_rand', 20);
setparm('plot_color_scheme', 'inflation');
setparm('plot_dem_posting', 90);
setparm('plot_pixels_scatterer', 3);
setparm('plot_scatterer_size', 120);
setparm('quick_est_gamma_flag', 'y');
setparm('ref_velocity', 0);
setparm('scla_deramp', 'n');
setparm('scla_drop_index', []);
setparm('scla_method', 'L2');
setparm('scn_deramp_ifg', []);
setparm('scn_kriging_flag', 'n');
setparm('scn_time_win', 365);
setparm('scn_wavelength', 100);
setparm('select_method', 'DENSITY');
setparm('select_reest_gamma_flag', 'y');
setparm('shade_rel_angle', [90 45]);
setparm('slc_osf', 1);
setparm('small_baseline_flag', 'n');
setparm('subtr_tropo', 'n');
setparm('tropo_method', 'a_l');
setparm('unwrap_alpha', 8);
setparm('unwrap_gold_alpha', 0.8);
setparm('unwrap_gold_n_win', 32);
setparm('unwrap_grid_size', 25);
setparm('unwrap_hold_good_values', 'n');
setparm('unwrap_la_error_flag', 'y');
setparm('unwrap_method', '3D');
setparm('unwrap_patch_phase', 'n');
setparm('unwrap_prefilter_flag', 'y');
setparm('unwrap_spatial_cost_func_flag', 'n');
setparm('unwrap_time_win', 365);
setparm('weed_max_noise', inf);
setparm('weed_neighbours', 'n');
setparm('weed_standard_dev', 1);
setparm('weed_time_win', 730);
setparm('weed_zero_elevation', 'n');
