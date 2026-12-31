function stamps_export(outdir)
%STAMPS_EXPORT  Write StaMPS PS results to CSV.
%
%   STAMPS_EXPORT(OUTDIR) must be called with the project directory as the
%   current directory. Produces, in OUTDIR:
%
%     ps_velocity.csv     one row per PS: lon, lat, height, LOS velocity
%                         (mm/yr), temporal coherence
%     ps_timeseries.csv   one row per PS: lon, lat, height, then one
%                         displacement column per acquisition date (mm)
%     ps_dates.csv        acquisition dates, in time-series column order
%     ps_summary.txt      run metadata and the parameters used
%
%   Sign convention follows StaMPS: positive is motion TOWARDS the
%   satellite (uplift, for a typical descending/ascending LOS).
%
%   Requires StaMPS steps 1-7 (velocity needs scla). Step 8 output is used
%   automatically when present.

if nargin < 1 || isempty(outdir)
    outdir = fullfile(pwd,'export');
end
if ~exist(outdir,'dir'), mkdir(outdir); end

fprintf('\n=== StaMPS export ===\n');
fprintf('  project : %s\n', pwd);
fprintf('  output  : %s\n', outdir);

% ---------------------------------------------------------------------
% Locate the result files
% ---------------------------------------------------------------------
if ~exist(fullfile(pwd,'psver.mat'),'file')
    error('stamps_export:noPsver', ...
          'No psver.mat in %s -- StaMPS has not been run here.', pwd);
end
load('psver');            %#ok<LOAD>  defines psver

psname   = sprintf('ps%d.mat',   psver);
hgtname  = sprintf('hgt%d.mat',  psver);
phuwname = sprintf('phuw%d.mat', psver);
sclaname = sprintf('scla%d.mat', psver);
scnname  = sprintf('scn%d.mat',  psver);
pmname   = sprintf('pm%d.mat',   psver);

for f = {psname, phuwname, sclaname}
    if ~exist(fullfile(pwd,f{1}),'file')
        error('stamps_export:missing', ...
            ['%s not found.\n' ...
             'Velocity export needs StaMPS steps 1-7. Run:\n' ...
             '    bash 03_run_stamps.sh 1 8'], f{1});
    end
end

ps = load(psname);
n_ps = size(ps.lonlat,1);
fprintf('  psver   : %d\n', psver);
fprintf('  PS      : %d\n', n_ps);

has_scn = exist(fullfile(pwd,scnname),'file') == 2;
% STAMPS_EXPORT_NO_SCN=1 exports the 'v-do' series even when step 8 has run,
% so a sweep can score the result with and without SCN removal.
if has_scn && strcmp(getenv('STAMPS_EXPORT_NO_SCN'), '1')
    fprintf('  STAMPS_EXPORT_NO_SCN=1 -- ignoring %s\n', scnname);
    has_scn = false;
end
if has_scn
    fprintf('  step 8 (scn) output found -- atmosphere will be removed\n');
    value_type = 'v-dso';
else
    fprintf('  no scn%d.mat -- step 8 not run, exporting without SCN removal\n', psver);
    value_type = 'v-do';
end
% STAMPS_EXPORT_NO_DERAMP=1 drops the orbital-ramp removal ('o'), giving
% 'v-d' / 'v-ds'. The ramp is fitted over the whole AOI per interferogram and
% can absorb part of a local quay-vs-surroundings trend.
no_deramp = strcmp(getenv('STAMPS_EXPORT_NO_DERAMP'), '1');
if no_deramp
    value_type = value_type(1:end-1);
    fprintf('  STAMPS_EXPORT_NO_DERAMP=1 -- orbital ramp kept (%s)\n', value_type);
end
% STAMPS_EXPORT_NO_DEM=1 keeps the DEM / look-angle error (scla): plain 'v' (or 'v-o').
% Only for comparing export options; needs SCN off. (2026-11-27)
no_dem = strcmp(getenv('STAMPS_EXPORT_NO_DEM'), '1');
if no_dem
    if has_scn
        error('stamps_export:noDemScn', 'STAMPS_EXPORT_NO_DEM needs STAMPS_EXPORT_NO_SCN=1');
    end
    value_type = strrep(value_type, 'v-d', 'v-');
    if strcmp(value_type, 'v-'), value_type = 'v'; end
    fprintf('  STAMPS_EXPORT_NO_DEM=1 -- DEM error kept (%s)\n', value_type);
end
% STAMPS_EXPORT_APS=a_linear subtracts TRAIN's linear phase-vs-height troposphere
% (tca<psver>.mat, from aps_linear) from velocity and time series: 'v-da' / 'v-dao'.
% ps_plot has no 'a' combined with 's', so SCN must be off. (2026-11-27)
aps_lin = strcmp(getenv('STAMPS_EXPORT_APS'), 'a_linear');
if aps_lin
    if has_scn
        error('stamps_export:apsScn', 'STAMPS_EXPORT_APS needs STAMPS_EXPORT_NO_SCN=1');
    end
    if ~exist(fullfile(pwd, sprintf('tca%d.mat', psver)), 'file')
        error('stamps_export:noTca', 'tca%d.mat not found -- run TRAIN aps_linear first', psver);
    end
    value_type = strrep(value_type, 'v-d', 'v-da');
    fprintf('  STAMPS_EXPORT_APS=a_linear -- TRAIN linear troposphere removed (%s)\n', value_type);
end

% ---------------------------------------------------------------------
% Velocity, via ps_plot so it matches exactly what StaMPS would display
%   plot_flag = -1 saves ph_disp to ps_plot_<value_type>.mat and opens
%   no figure, which is what makes this work under -nodisplay.
% ---------------------------------------------------------------------
fprintf('\n-- mean LOS velocity (%s) --\n', value_type);
if aps_lin
    ps_plot(value_type, -1, 'a_linear');   % 'a_linear', not 'a_l': parseplotprm only strips the long form
else
    ps_plot(value_type, -1);
end

vfile = sprintf('ps_plot_%s.mat', value_type);
if ~exist(fullfile(pwd,vfile),'file')
    error('stamps_export:noVelocity','ps_plot did not produce %s', vfile);
end
V = load(vfile);
vel = double(V.ph_disp(:));      % mm/yr, +ve towards satellite
if numel(vel) ~= n_ps
    error('stamps_export:sizeMismatch', ...
          'velocity has %d values but ps%d.mat has %d points', ...
          numel(vel), psver, n_ps);
end

% ---------------------------------------------------------------------
% Height and temporal coherence
% ---------------------------------------------------------------------
if exist(fullfile(pwd,hgtname),'file')
    H = load(hgtname); hgt = double(H.hgt(:));
else
    hgt = nan(n_ps,1);
end

coh = nan(n_ps,1);
if exist(fullfile(pwd,pmname),'file')
    P = load(pmname,'coh_ps');
    if isfield(P,'coh_ps') && numel(P.coh_ps) == n_ps
        coh = double(P.coh_ps(:));
    end
end

% ---------------------------------------------------------------------
% Displacement time series
%   Mirrors the ps_plot 'v-do' / 'v-dso' corrections, plus the master
%   atmosphere term (C_ps_uw) that ps_plot only subtracts in ts mode.
% ---------------------------------------------------------------------
fprintf('\n-- displacement time series --\n');

U    = load(phuwname, 'ph_uw');
scla = load(sclaname);
ph   = double(U.ph_uw);

if ~no_dem
    ph = ph - scla.ph_scla;                            % DEM / look-angle error
end
if aps_lin
    A  = load(sprintf('tca%d.mat', psver), 'ph_tropo_linear');
    ph = ph - double(A.ph_tropo_linear);               % TRAIN linear troposphere
end
if isfield(scla,'C_ps_uw')
    ph = ph - repmat(scla.C_ps_uw, 1, size(ph,2));     % master atmosphere
else
    fprintf('  (no C_ps_uw -- master atmosphere not removed)\n');
end
if has_scn
    S  = load(scnname, 'ph_scn_slave');
    ph = ph - double(S.ph_scn_slave);                  % spatially-corr. noise
end
if ~no_deramp
    ph = ps_deramp(ps, ph);                            % orbital ramp
end

% Reference to the same points ps_plot uses (parms ref_* -- by default all
% points, i.e. the scene mean).
ref_ps = ps_setref;
ph = ph - repmat(nanmean(ph(ref_ps,:),1), n_ps, 1);

lambda  = getparm('lambda');
disp_mm = -ph * lambda * 1000 / (4*pi);                % +ve towards satellite

dates = ps.day(:);
fprintf('  %d acquisitions, %s .. %s\n', numel(dates), ...
        datestr(min(dates),'yyyy-mm-dd'), datestr(max(dates),'yyyy-mm-dd'));

% ---------------------------------------------------------------------
% Write CSVs
% ---------------------------------------------------------------------
lon = double(ps.lonlat(:,1));
lat = double(ps.lonlat(:,2));

velfile = fullfile(outdir,'ps_velocity.csv');
T = table(lon, lat, hgt, vel, coh, ...
    'VariableNames', {'lon','lat','height_m','vel_mm_yr','coherence'});
writetable(T, velfile);
fprintf('\n  wrote %s (%d rows)\n', velfile, height(T));

% The master epoch is flagged because its column is NOT deformation.
% The master's unwrapped phase is zero by construction, so after the
% master-atmosphere term C_ps_uw is subtracted (which ps_plot also does in
% ts mode) that column holds -C_ps_uw: a smooth atmospheric field. Treat
% it as a reference epoch, not as a measurement.
is_master = false(numel(dates),1);
is_master(ps.master_ix) = true;

datefile = fullfile(outdir,'ps_dates.csv');
Td = table((1:numel(dates))', cellstr(datestr(dates,'yyyy-mm-dd')), is_master, ...
    'VariableNames', {'index','date','is_master'});
writetable(Td, datefile);
fprintf('  wrote %s (master epoch = %s)\n', datefile, ...
        datestr(dates(ps.master_ix),'yyyy-mm-dd'));

tsfile = fullfile(outdir,'ps_timeseries.csv');
dcols = arrayfun(@(d) ['d_' datestr(d,'yyyymmdd')], dates, 'UniformOutput', false);
Tt = [table(lon, lat, hgt, 'VariableNames', {'lon','lat','height_m'}), ...
      array2table(disp_mm, 'VariableNames', dcols)];
writetable(Tt, tsfile);
fprintf('  wrote %s (%d rows x %d dates)\n', tsfile, height(Tt), numel(dates));

% ---------------------------------------------------------------------
% Summary
% ---------------------------------------------------------------------
sumfile = fullfile(outdir,'ps_summary.txt');
fid = fopen(sumfile,'w');
c = onCleanup(@() fclose(fid));
fprintf(fid,'StaMPS PS export\n');
fprintf(fid,'exported          : %s\n', datestr(now,'yyyy-mm-dd HH:MM:SS'));
fprintf(fid,'project directory : %s\n', pwd);
fprintf(fid,'psver             : %d\n', psver);
fprintf(fid,'PS points         : %d\n', n_ps);
fprintf(fid,'acquisitions      : %d (%s .. %s)\n', numel(dates), ...
        datestr(min(dates),'yyyy-mm-dd'), datestr(max(dates),'yyyy-mm-dd'));
fprintf(fid,'master            : %s\n', datestr(ps.master_day,'yyyy-mm-dd'));
fprintf(fid,'velocity source   : ps_plot(''%s'')\n', value_type);
fprintf(fid,'step 8 (scn) used : %s\n', mat2str(has_scn));
fprintf(fid,'wavelength        : %g m\n', lambda);
fprintf(fid,'\nsign convention   : positive = motion TOWARDS the satellite\n');
fprintf(fid,'master epoch      : %s -- this time-series column is the master\n', ...
        datestr(dates(ps.master_ix),'yyyy-mm-dd'));
fprintf(fid,'                    atmospheric screen (-C_ps_uw), NOT deformation.\n');
fprintf(fid,'velocity range    : %.2f to %.2f mm/yr\n', min(vel), max(vel));
fprintf(fid,'velocity std dev  : %.2f mm/yr\n', std(vel));
fprintf(fid,'\n--- parameters ---\n');
parms = load('parms.mat');
fn = sort(fieldnames(parms));
for i = 1:numel(fn)
    v = parms.(fn{i});
    if ischar(v)
        fprintf(fid,'%-32s %s\n', fn{i}, v);
    elseif isnumeric(v) && isscalar(v)
        fprintf(fid,'%-32s %g\n', fn{i}, v);
    elseif isnumeric(v) && numel(v) <= 8
        fprintf(fid,'%-32s %s\n', fn{i}, mat2str(v));
    end
end
clear c
fprintf('  wrote %s\n', sumfile);

fprintf('\n=== export complete ===\n');
fprintf('  %d PS, velocity %.2f to %.2f mm/yr\n', n_ps, min(vel), max(vel));

end
