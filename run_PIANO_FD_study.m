function run_PIANO_FD_study()
%RUN_PIANO_FD_STUDY  Parallel seed x ablation sweep for PIANO-FD.
%
%   Produces the statistics the paper needs: mean +/- std of the best
%   metrics over multiple Poisson noise realisations, for the full
%   model and each ablation variant, plus paired significance tests.
%
%   PARALLELISM
%     A single reconstruction is sequential and cannot be parfor'd, but
%     the (seed x variant) grid is embarrassingly parallel. Two modes:
%       execMode = 'cpu' : parpool of CPU workers, one full
%                          reconstruction per worker, across all cores
%                          (best throughput for the whole sweep).
%       execMode = 'gpu' : serial loop, each reconstruction on the GPU
%                          (fastest per run; one GPU => no parfor to
%                          avoid device contention).
%     MATLAB's intrinsics already multithread sparse matvec / elementwise
%     ops across all cores within each reconstruction.
%
%   Requires on path: buildWeightMatrix.m, PIANO_FD_MLEM.m,
%   compute_recon_metrics.m, and thoraxphantom.tif (else Shepp-Logan).

%% ----------------------- CONFIG ------------------------------------
cfg.phantom_file = 'L109_FD.png';   % Mayo/AAPM LDCT, patient L109,
                                    % full-dose abdomen slice (256x256)
cfg.n            = 256;          % full-scale, matches paper text
cfg.angle        = 0:10:359;     % 36 projection views
cfg.I0           = 1e5;          % incident photons/ray
cfg.iter         = 500;          % full-scale
cfg.metricStride = 10;           % metrics every 10 iters
cfg.nSeeds       = 10;           % full-scale, Wilcoxon p=2e-3 floor
cfg.delta_t      = 0.25;
cfg.kappa        = 5;            % unused by PIANO-FD (signature only)
cfg.execMode     = 'gpu';        % GPU serial loop (workstation; fastest)
                                 % options: 'cpu_serial' | 'cpu' (parfor) | 'gpu'
cfg.nWorkers     = max(2, feature('numcores')-1);   % only used in 'cpu' mode

% Ablation variants. v2: Full now uses gentler coherence (alpha=0.3) and
% the metric pipeline correctly measures POST-DC. We additionally include
% a strong-coherence row (alpha=1.0, the previous over-aggressive setting)
% and a no-DC row so each new component is isolated.
variants = struct( ...
  'name', {'Full','noPhoton','noTensor','addCoh','strongCoh','addDC','addFuzzy'}, ...
  'pv',   { {'UseCoherence',false,'DCSteps',0}, ...             % PW-STAD: photon + tensor ONLY (final 2-component)
            {'__noPhoton__',true,'UseCoherence',false,'DCSteps',0}, ... % - photon (constant prior weight)
            {'Rho',0,'UseCoherence',false,'DCSteps',0}, ...      % - structure tensor (collapse)
            {'UseCoherence',true,'CoherenceAlpha',0.3,'DCSteps',0}, ... % + coherence (alpha=0.3)
            {'UseCoherence',true,'CoherenceAlpha',1.0,'DCSteps',0}, ... % + aggressive coherence
            {'UseCoherence',false,'DCSteps',3}, ...              % + DC refinement
            {'UseCoherence',false,'DCSteps',0,'UseFuzzy',true} } ); % + fuzzy edge-stopping
nVar = numel(variants);

%% ----------------------- GEOMETRY (built once) ---------------------
n = cfg.n;
if exist(cfg.phantom_file,'file')
    raw = imread(cfg.phantom_file);
    if size(raw,3) > 1, raw = rgb2gray(raw); end
    f_gt_img = double(imresize(raw,[n n],'bicubic'));
    fprintf('Loaded phantom: %s\n', cfg.phantom_file);
else
    warning('%s NOT FOUND -- using Shepp-Logan fallback! Results will NOT be on Mayo data.', cfg.phantom_file);
    f_gt_img = phantom('Modified Shepp-Logan',n)*255;
end
f_gt_img = max(f_gt_img,0);
f_gt_img = f_gt_img / max(f_gt_img(:));   % normalise to [0,1] (match run_view_sweep)
f_gt_vec = reshape(f_gt_img,[n*n,1]);

fprintf('Building system matrix ...\n');
[Weights, ~] = buildWeightMatrix(f_gt_img, cfg.angle, 'simple');

% Poisson noise constants.
% IMPORTANT: use Pf = Weights*f_gt (the same forward model the
% reconstructions use), NOT the buildWeightMatrix 'p' output, so the
% ablation matches run_view_sweep.m EXACTLY (same projections, same nrm,
% same effective dose). nrm divided by 5 as in run_view_sweep.m.
Pf  = Weights * f_gt_vec;
nrm = max(Pf(:)) / 5;
if nrm == 0, nrm = 1; end

%% ----------------------- JOB GRID ----------------------------------
[SS, VV] = ndgrid(1:cfg.nSeeds, 1:nVar);
seedOf = SS(:);  varOf = VV(:);  nJobs = numel(seedOf);

bestPSNR = zeros(nJobs,1); bestCP = zeros(nJobs,1); bestMSSIM = zeros(nJobs,1);
bestSNR  = zeros(nJobs,1); bestNMSE = zeros(nJobs,1);

useGPU       = strcmpi(cfg.execMode,'gpu');
useCpuSerial = strcmpi(cfg.execMode,'cpu_serial');

%% ----------------------- RUN ---------------------------------------
if useGPU
    fprintf('Running %d jobs SERIALLY on GPU ...\n', nJobs);
    Wd = gpuArray(sparse(Weights));
    for j = 1:nJobs
        [bestPSNR(j),bestCP(j),bestMSSIM(j),bestSNR(j),bestNMSE(j)] = ...
            run_one(seedOf(j), variants(varOf(j)), Wd, Pf, nrm, ...
                    f_gt_vec, cfg, true);
        fprintf('  job %d/%d (seed %d, %s) PSNR=%.3f\n', j, nJobs, ...
                seedOf(j), variants(varOf(j)).name, bestPSNR(j));
    end
elseif useCpuSerial
    fprintf('Running %d jobs SERIALLY on CPU (no parfor; low-RAM mode) ...\n', nJobs);
    Wc = Weights;
    for j = 1:nJobs
        [bestPSNR(j),bestCP(j),bestMSSIM(j),bestSNR(j),bestNMSE(j)] = ...
            run_one(seedOf(j), variants(varOf(j)), Wc, Pf, nrm, ...
                    f_gt_vec, cfg, false);
        fprintf('  job %d/%d (seed %d, %-11s) PSNR=%.3f\n', j, nJobs, ...
                seedOf(j), variants(varOf(j)).name, bestPSNR(j));
        % incremental checkpoint every job (cheap, < 1KB)
        save('piano_fd_study_partial.mat', ...
             'bestPSNR','bestCP','bestMSSIM','bestSNR','bestNMSE', ...
             'seedOf','varOf','variants','cfg','j');
    end
else
    fprintf('Running %d jobs on %d CPU workers (parfor) ...\n', nJobs, cfg.nWorkers);
    pool = gcp('nocreate');
    if isempty(pool), parpool('Processes', cfg.nWorkers); end
    Wc = Weights;   % broadcast (CPU sparse)
    parfor j = 1:nJobs
        [bestPSNR(j),bestCP(j),bestMSSIM(j),bestSNR(j),bestNMSE(j)] = ...
            run_one(seedOf(j), variants(varOf(j)), Wc, Pf, nrm, ...
                    f_gt_vec, cfg, false);
    end
end

%% ----------------------- AGGREGATE ---------------------------------
fprintf('\n================ PIANO-FD ablation (mean +/- std over %d seeds) ============\n', cfg.nSeeds);
fprintf('%-10s %14s %14s %14s\n','Variant','PSNR(dB)','CP','MSSIM');
agg = struct();
for v = 1:nVar
    idx = (varOf==v);
    agg(v).name  = variants(v).name;
    agg(v).psnr  = bestPSNR(idx);
    agg(v).cp    = bestCP(idx);
    agg(v).mssim = bestMSSIM(idx);
    fprintf('%-10s %7.3f+-%.3f %7.4f+-%.4f %7.4f+-%.4f\n', variants(v).name, ...
        mean(bestPSNR(idx)), std(bestPSNR(idx)), ...
        mean(bestCP(idx)),   std(bestCP(idx)), ...
        mean(bestMSSIM(idx)),std(bestMSSIM(idx)));
end

% Paired test: Full vs each ablation (Wilcoxon signed-rank if available)
fprintf('\nPaired test (Full vs ablation) on PSNR:\n');
for v = 2:nVar
    a = agg(1).psnr; b = agg(v).psnr;
    try
        pval = signrank(a, b);
        fprintf('  Full vs %-9s : p = %.4g\n', variants(v).name, pval);
    catch
        [~,pval] = ttest(a, b);   %#ok fallback if no Stats toolbox signrank
        fprintf('  Full vs %-9s : p = %.4g (paired t-test)\n', variants(v).name, pval);
    end
end

save('piano_fd_study.mat','agg','bestPSNR','bestCP','bestMSSIM', ...
     'bestSNR','bestNMSE','seedOf','varOf','cfg','variants');
fprintf('\nSaved -> piano_fd_study.mat\n');
end


% =====================================================================
function [bP,bCP,bM,bSNR,bNMSE] = run_one(seed, variant, W, Pf, nrm, ...
                                          f_gt_vec, cfg, useGPU)
% One full reconstruction for a given seed + variant; returns best metrics.
rng(seed);                                   % reproducible Poisson
atten   = Pf / nrm;
counts  = max(poissrnd(cfg.I0 * exp(-atten)), 1);
g_meas  = -log(counts / cfg.I0) * nrm;
varProj = (nrm.^2) ./ counts;

% Variant param handling
pv = variant.pv;
noPhoton = false;
keep = true(1,numel(pv));
for i = 1:2:numel(pv)
    if strcmp(pv{i},'__noPhoton__')
        noPhoton = pv{i+1}; keep(i)=false; keep(i+1)=false;
    end
end
pv = pv(keep);
if noPhoton, varProj = []; end

if useGPU
    g_meas = gpuArray(g_meas);
    if ~isempty(varProj), varProj = gpuArray(varProj); end
    fgt = gpuArray(f_gt_vec);
else
    fgt = f_gt_vec;
end

[~,~,~,snr_v,psnr_v,cp,nmse,mssim] = PIANO_FD_MLEM( ...
    W, g_meas, fgt, cfg.kappa, cfg.iter, cfg.delta_t, varProj, ...
    'PhantomSize', cfg.n, 'MetricStride', cfg.metricStride, pv{:});

% Use FINAL-iterate metrics (consistent with what is actually returned in
% deployment; also exposes the DC refinement step that operates only on
% the final image). Previously we used max() over iterations, which hid
% the DC step's effect entirely.
bP    = psnr_v(end);
bCP   = cp(end);
bM    = mssim(end);
bSNR  = snr_v(end);
bNMSE = nmse(end);
end
