%% ================ run_view_sweep.m ====================================
%  View-sweep study (Cheung et al.-style "crossover regime" analysis):
%  reconstruct the same phantom with the same noise model at MULTIPLE
%  projection counts, and report PSNR/SSIM vs n_views for several
%  methods. The headline figure of the paper.
%
%  Methods kept here are the 4 most informative:
%     1. Classical MLEM           (no prior baseline)
%     2. MLEM+AD                  (classical regularised baseline)
%     3. PnP-DRUNet               (strong trained deep prior)
%     4. PW-STAD (proposed)       (training-free, doubly-adaptive lam + DC)
%
%  RED-CNN and DPS-CT are skipped here for runtime (they will appear in
%  the SOTA table at the FIXED operating point). DPS-CT alone would add
%  ~45 min per nproj.
%
%  Same geometry/noise/iteration budget as main_PWSTAD_SOTA.m at each
%  nproj so results are comparable to the SOTA table.
%
%  Outputs:
%     view_sweep_results.mat   --  numeric metric matrices
%     view_sweep_psnr.png      --  PSNR vs nproj plot
%     view_sweep_ssim.png      --  SSIM vs nproj plot
% =====================================================================

clear; clc; close all;
rng(0,'twister');

%% ====================== USER FLAGS ==================================
opt.useGPU      = true;        % GPU mode (workstation); set false for CPU laptop
opt.poissonI0   = 1e5;
opt.iter_MLEM   = 500;         % full-scale, match SOTA driver
opt.kappa       = 5;
opt.delta_t     = 0.25;
opt.phantomSize = 256;         % full-scale, match paper text
opt.outDir      = './view_sweep_results';
if ~exist(opt.outDir,'dir'), mkdir(opt.outDir); end

% Projection counts: 6 points covering the full crossover regime
% (very sparse to moderately dense). This is the headline curve.
nproj_list  = [6, 12, 24, 36, 60, 120];

%% ====================== GPU INITIALIZATION ==========================
useGPU = false;
if opt.useGPU
    try
        gpu = gpuDevice(1);
        fprintf('GPU: %s, %.2f GB free\n', gpu.Name, gpu.AvailableMemory/1e9);
        reset(gpu); useGPU = true;
    catch ME
        warning('GPU unavailable: %s', ME.message);
    end
end
if ~useGPU, fprintf('Running on CPU.\n'); end

%% ====================== PHANTOM =====================================
% Mayo/AAPM Low-Dose CT Grand Challenge, patient L109, full-dose
% abdomen slice (256x256). SAME phantom as run_PIANO_FD_study so the
% ablation and the view-sweep are consistent.
n = opt.phantomSize;
phantom_file = 'L109_FD.png';
if exist(phantom_file,'file')
    raw = imread(phantom_file);
    if size(raw,3) > 1, raw = rgb2gray(raw); end
    f_gt_img = double(imresize(raw, [n n], 'bicubic'));
    fprintf('Loaded phantom: %s\n', phantom_file);
else
    warning('L109_FD.png NOT FOUND -- using Shepp-Logan fallback! Results will NOT be on Mayo data.');
    f_gt_img = phantom(n);
end
f_gt_img    = max(f_gt_img,0);
f_gt_img    = f_gt_img / max(f_gt_img(:));
f_gt_vec    = f_gt_img(:);
if useGPU, f_gt_vec_dev = gpuArray(f_gt_vec); else, f_gt_vec_dev = f_gt_vec; end

%% ====================== DEEP DENOISER (once) ========================
fprintf('Loading DnCNN denoiser ...\n');
deepNet = getDeepDenoiser();

%% ====================== DRIVER LOOP =================================
methods = {'MLEM','MLEM+AD','RED-CNN','PnP-DRUNet','PW-STAD'};
nM = numel(methods);
nP = numel(nproj_list);

% metric matrices: rows = methods, cols = nproj
PSNR_mat = nan(nM, nP);
SSIM_mat = nan(nM, nP);
CP_mat   = nan(nM, nP);
TIME_mat = nan(nM, nP);

for ip = 1:nP
    nv = nproj_list(ip);
    angle = linspace(0, 360, nv+1); angle = angle(1:end-1);
    fprintf('\n========== n_proj = %d  (%d/%d) ==========\n', nv, ip, nP);

    % --- system matrix ---
    fprintf('Building weight matrix (%d views) ...\n', nv);
    [Weights, ~, ~, ~] = buildWeightMatrix(f_gt_img, angle, 'simple');

    % GPU has a hard cap on single-variable size. Very large sparse
    % matrices (e.g. 120 views) can exceed it, so fall back to CPU for
    % this nproj only. The reconstruction functions handle CPU inputs
    % (deep methods gather internally; PIANO_FD multithreads on CPU).
    useGPU_this = useGPU;
    if useGPU
        try
            Weights_dev = gpuArray(Weights);
        catch ME
            warning('nproj=%d: sparse matrix too large for GPU (%s). Falling back to CPU for this nproj.', ...
                    nv, ME.message);
            Weights_dev = Weights;          % CPU
            useGPU_this = false;
        end
    else
        Weights_dev = Weights;
    end

    % --- Poisson noise on projections ---
    Proj_clean = Weights * f_gt_vec;
    nrm = max(Proj_clean(:)) / 5;
    if nrm == 0, nrm = 1; end
    proj_scaled    = Proj_clean / nrm;
    photon_counts  = poissrnd(opt.poissonI0 .* exp(-proj_scaled));
    photon_counts  = max(photon_counts, 1);
    Proj_noisy     = -log(photon_counts / opt.poissonI0) * nrm;
    varProj        = (nrm.^2) ./ photon_counts;
    if useGPU_this
        Proj_noisy = gpuArray(Proj_noisy);
        varProj    = gpuArray(varProj);
        f_gt_vec_dev = gpuArray(f_gt_vec);
    else
        f_gt_vec_dev = f_gt_vec;
    end

    % --- 1. MLEM ---
    t0 = tic;
    [X1,~,~,~,~,~,~,~,~,~] = MLEM_o3(Weights_dev, Proj_noisy, f_gt_vec_dev, ...
        opt.kappa, opt.iter_MLEM, opt.delta_t, 0, 0);
    TIME_mat(1,ip) = toc(t0);
    [~,~,~,p1,c1,~,m1] = compute_recon_metrics_norm(X1, f_gt_vec_dev, n);
    PSNR_mat(1,ip)=p1; SSIM_mat(1,ip)=m1; CP_mat(1,ip)=c1;
    fprintf('  MLEM       : PSNR %.2f  SSIM %.3f  (%.1fs)\n', p1, m1, TIME_mat(1,ip));

    % --- 2. MLEM+AD ---
    t0 = tic;
    [X2,~,~,~,~,~,~,~,~,~] = MLEM_o3(Weights_dev, Proj_noisy, f_gt_vec_dev, ...
        opt.kappa, opt.iter_MLEM, opt.delta_t, 1, 0);
    TIME_mat(2,ip) = toc(t0);
    [~,~,~,p2,c2,~,m2] = compute_recon_metrics_norm(X2, f_gt_vec_dev, n);
    PSNR_mat(2,ip)=p2; SSIM_mat(2,ip)=m2; CP_mat(2,ip)=c2;
    fprintf('  MLEM+AD    : PSNR %.2f  SSIM %.3f  (%.1fs)\n', p2, m2, TIME_mat(2,ip));

    % --- 3. RED-CNN ---
    t0 = tic;
    [X3,~,~,~,~,~,~,~,~,~] = RED_CNN_MLEM(Weights_dev, Proj_noisy, f_gt_vec_dev, ...
        opt.kappa, opt.iter_MLEM, opt.delta_t, deepNet, 'PhantomSize', n);
    TIME_mat(3,ip) = toc(t0);
    [~,~,~,p3,c3,~,m3] = compute_recon_metrics_norm(X3, f_gt_vec_dev, n);
    PSNR_mat(3,ip)=p3; SSIM_mat(3,ip)=m3; CP_mat(3,ip)=c3;
    fprintf('  RED-CNN    : PSNR %.2f  SSIM %.3f  (%.1fs)\n', p3, m3, TIME_mat(3,ip));

    % --- 4. PnP-DRUNet ---
    t0 = tic;
    [X4,~,~,~,~,~,~,~,~,~] = PnP_DRUNet_MLEM(Weights_dev, Proj_noisy, f_gt_vec_dev, ...
        opt.kappa, opt.iter_MLEM, opt.delta_t, deepNet, 'PhantomSize', n);
    TIME_mat(4,ip) = toc(t0);
    [~,~,~,p4,c4,~,m4] = compute_recon_metrics_norm(X4, f_gt_vec_dev, n);
    PSNR_mat(4,ip)=p4; SSIM_mat(4,ip)=m4; CP_mat(4,ip)=c4;
    fprintf('  PnP-DRUNet : PSNR %.2f  SSIM %.3f  (%.1fs)\n', p4, m4, TIME_mat(4,ip));

    % --- 5. PW-STAD (proposed; final 2-component: photon + structure
    % tensor only. Coherence and DC dropped per ablation -- they gave no
    % statistically significant gain. This matches the paper's method.) ---
    t0 = tic;
    [X5,~,~,~,~,~,~,~,~,~] = PIANO_FD_MLEM(Weights_dev, Proj_noisy, f_gt_vec_dev, ...
        opt.kappa, opt.iter_MLEM, opt.delta_t, varProj, ...
        'PhantomSize', n, 'MetricStride', 25, ...
        'UseCoherence', false, 'DCSteps', 0);
    TIME_mat(5,ip) = toc(t0);
    [~,~,~,p5,c5,~,m5] = compute_recon_metrics_norm(X5, f_gt_vec_dev, n);
    PSNR_mat(5,ip)=p5; SSIM_mat(5,ip)=m5; CP_mat(5,ip)=c5;
    fprintf('  PW-STAD    : PSNR %.2f  SSIM %.3f  (%.1fs)\n', p5, m5, TIME_mat(5,ip));

    % --- qualitative panels: save each reconstruction at EVERY view count
    % as a normalised PNG (SAME min-max normalisation used by the
    % quantitative metric pipeline, so the figure grid and the tables are
    % perfectly consistent). Filenames carry the view count, e.g.
    % mayo_pwstad_v36.png, enabling a Cheung-style methods x nproj grid.
    Xs   = {X1, X2, X3, X4, X5};
    tags = {'mlem','mlemad','redcnn','drunet','pwstad'};
    if ip == 1   % ground truth once (same for all view counts)
        imwrite(reshape(gather(f_gt_vec),[n n]), ...
                fullfile(opt.outDir,'mayo_gt.png'));
    end
    for q = 1:numel(Xs)
        im = double(gather(Xs{q}(:)));
        im(~isfinite(im)) = 0;                       % NaN/Inf -> 0
        lo = min(im); hi = max(im);
        if ~(hi>lo), lo = 0; hi = 1; end
        im = reshape((im-lo)/(hi-lo), [n n]);        % min-max -> [0,1]
        imwrite(im, fullfile(opt.outDir, ...
                sprintf('mayo_%s_v%d.png', tags{q}, nv)));
    end
    fprintf('  [qualitative PNGs saved at nproj=%d]\n', nv);

    % --- incremental save: don't lose progress if MATLAB/laptop crashes ---
    save(fullfile(opt.outDir,'view_sweep_partial.mat'), ...
         'nproj_list','methods','PSNR_mat','SSIM_mat','CP_mat','TIME_mat','ip');
    fprintf('  [checkpoint saved after nproj=%d]\n', nv);
end   % <-- end of "for ip = 1:nP" loop

%% ====================== SAVE + REPORT ===============================
save(fullfile(opt.outDir,'view_sweep_results.mat'), ...
     'nproj_list','methods','PSNR_mat','SSIM_mat','CP_mat','TIME_mat');

fprintf('\n========== PSNR (dB) ==========\n');
fprintf('%-11s', 'n_proj:'); fprintf('%9d', nproj_list); fprintf('\n');
for i = 1:nM
    fprintf('%-11s', methods{i}); fprintf('%9.2f', PSNR_mat(i,:)); fprintf('\n');
end
fprintf('\n========== SSIM ==========\n');
fprintf('%-11s', 'n_proj:'); fprintf('%9d', nproj_list); fprintf('\n');
for i = 1:nM
    fprintf('%-11s', methods{i}); fprintf('%9.3f', SSIM_mat(i,:)); fprintf('\n');
end
fprintf('\n========== Time (s) ==========\n');
fprintf('%-11s', 'n_proj:'); fprintf('%9d', nproj_list); fprintf('\n');
for i = 1:nM
    fprintf('%-11s', methods{i}); fprintf('%9.1f', TIME_mat(i,:)); fprintf('\n');
end

%% ====================== PLOTS =======================================
styles = {'-o','-s','-^','-d','-p'};
colors = lines(nM);

figure('Position',[100 100 720 360]);
for i = 1:nM
    semilogx(nproj_list, PSNR_mat(i,:), styles{i}, 'LineWidth', 1.8, ...
        'Color', colors(i,:), 'MarkerFaceColor', colors(i,:), 'MarkerSize', 7); hold on;
end
grid on; xlabel('Number of projections (n_{proj})','FontSize',12);
ylabel('PSNR (dB)','FontSize',12); legend(methods,'Location','southeast');
title('PSNR vs projection count (low-dose Poisson, I_0=10^5)');
saveas(gcf, fullfile(opt.outDir,'view_sweep_psnr.png'));

figure('Position',[100 100 720 360]);
for i = 1:nM
    semilogx(nproj_list, SSIM_mat(i,:), styles{i}, 'LineWidth', 1.8, ...
        'Color', colors(i,:), 'MarkerFaceColor', colors(i,:), 'MarkerSize', 7); hold on;
end
grid on; xlabel('Number of projections (n_{proj})','FontSize',12);
ylabel('SSIM','FontSize',12); legend(methods,'Location','southeast');
title('SSIM vs projection count (low-dose Poisson, I_0=10^5)');
saveas(gcf, fullfile(opt.outDir,'view_sweep_ssim.png'));

fprintf('\nSaved results + plots to %s\n', opt.outDir);
fprintf('Done.\n');

% NOTE: compute_recon_metrics_norm is now a standalone file
% (compute_recon_metrics_norm.m) so this stays a clean script with no
% trailing local function (avoids "Function definitions not supported
% in this context" on stricter MATLAB script parsing).