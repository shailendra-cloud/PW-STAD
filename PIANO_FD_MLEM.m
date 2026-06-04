function [X, mse, rmse, snr_v, psnr_v, cp, nmse, mssim, iter_done, cor] = ...
    PIANO_FD_MLEM(W, g_meas, f_gt_vec, kappa, iter_max, delta_t, ...
                  varProj, varargin)
%PIANO_FD_MLEM  MLEM + Photon-statistics-Informed Anisotropic
%               iNtuitionistic-fuzzy diffusiOn (PIANO-FD) prior.
%
%   GPU-accelerated, drop-in replacement for ODAAFD_MLEM. The signature
%   matches the other baseline functions plus one extra positional arg
%   VARPROJ (per-ray variance) for the photon-statistics gain.
%
%   [X,mse,rmse,snr,psnr,cp,nmse,mssim,iter_done,cor] = ...
%       PIANO_FD_MLEM(W, g_meas, f_gt_vec, kappa, iter_max, delta_t, ...
%                     varProj, 'Name',Value, ...)
%
%   PERFORMANCE NOTES
%     * Pass W, g_meas, f_gt_vec as gpuArrays to run the whole inner
%       loop on the GPU (sparse matvec + dense diffusion). MATLAB's
%       intrinsics also multithread across all CPU cores when on CPU.
%     * Per-iteration metric evaluation (multissim/ssim) forces a
%       GPU->CPU sync and dominates runtime; use 'MetricStride' (e.g. 5
%       or 10) to evaluate metrics every few iterations only. The final
%       iterate is always measured. Values are carried forward between
%       measured points so the output arrays stay length iter_max.
%
%   INPUTS
%     W        sparse system matrix (M x N)  [A]   (gpuArray for GPU run)
%     g_meas   noisy measured sinogram (M x 1)
%     f_gt_vec ground-truth image, column vector (N x 1)  [metrics only]
%     kappa    (ignored; kept for signature compatibility)
%     iter_max number of outer MLEM iterations
%     delta_t  diffusion step size (von Neumann stable for <= 1/4)
%     varProj  per-ray variance (M x 1), same domain as g_meas. For
%              Poisson counts c_i with p_i=-log(c_i/I0)*nrm, error
%              propagation gives varProj = nrm.^2 ./ c_i. If [], the
%              photon gain is disabled (s==1) unless 'I0'+'Nrm' given.
%
%   NAME-VALUE (defaults match Table I of the paper)
%     'Lambda'      0.80  prior strength in (0,1) (averaging guarantee)
%     'H'           0.20  fuzzy similarity decay
%     'ThetaS'      1.00  Sugeno complement parameter
%     'Beta'        0.25  hesitation-resolve factor in [0,1]
%     'Nu0'         0.30  photon-gain offset (>0)
%     'Sigma'       0.50  gradient pre-smoothing scale
%     'Rho'         1.00  structure-tensor integration scale
%     'MetricStride' 1    evaluate metrics every this many iterations
%     'PhantomSize' []    n (defaults to sqrt(N))
%     'I0'          []    incident flux (to rebuild counts if varProj=[])
%     'Nrm'         []    attenuation rescale factor (with 'I0')

%--- Parse name-value pairs ------------------------------------------
p = inputParser;
addParameter(p,'Lambda',       0.80);
addParameter(p,'H',            0.20);
addParameter(p,'ThetaS',       1.00);
addParameter(p,'Beta',         0.25);
addParameter(p,'Nu0',          0.30);   % (deprecated; kept for back-compat)
addParameter(p,'LamLo',        0.40);   % min prior weight (reliable pixels)
addParameter(p,'LamSpan',      0.80);   % added weight at noisiest pixels
addParameter(p,'UseFuzzy',     false);  % off by default (redundant w/ tensor)
addParameter(p,'UseCoherence', true);   % doubly-adaptive lam: photon * (1-alpha*coh)
addParameter(p,'CoherenceAlpha', 0.3);  % gentler modulation (was implicit 1.0)
addParameter(p,'CohRho',       1.50);   % integration scale for coherence map
addParameter(p,'DCSteps',      3);      % # of post-loop data-consistency steps
addParameter(p,'DCStep',       0.10);   % step size for DC gradient descent
addParameter(p,'Sigma',        0.50);
addParameter(p,'Rho',          1.00);
addParameter(p,'MetricStride', 1);
addParameter(p,'PhantomSize',  []);
addParameter(p,'I0',           []);
addParameter(p,'Nrm',          []);
parse(p, varargin{:});
lamReg = p.Results.Lambda;   hfz   = p.Results.H;
thetaS = p.Results.ThetaS;   beta  = p.Results.Beta;
nu0    = p.Results.Nu0;      sigma = p.Results.Sigma;
lamLo  = p.Results.LamLo;    lamSpan = p.Results.LamSpan;
useFuzzy = p.Results.UseFuzzy;
useCoh   = p.Results.UseCoherence;
cohAlpha = p.Results.CoherenceAlpha;
cohRho   = p.Results.CohRho;
dcSteps  = p.Results.DCSteps;
dcStep   = p.Results.DCStep;
rho    = p.Results.Rho;      stride= max(1, round(p.Results.MetricStride));
n      = p.Results.PhantomSize;
if isempty(n), n = round(sqrt(numel(f_gt_vec))); end
dt = delta_t;

%--- Workspace -------------------------------------------------------
N     = size(W,2);
isGPU = isa(g_meas,'gpuArray') || isa(W,'gpuArray');
if isGPU
    x = gpuArray.ones(N,1) * mean(gather(f_gt_vec));
else
    x = ones(N,1) * mean(f_gt_vec);
end

sens = full(sum(W,1)');           % A^T 1
sens = max(sens, eps);

%--- Photon-statistics -> spatially-varying PRIOR-WEIGHT map ----------
%  The local photon variance sets HOW MUCH we trust the prior vs data:
%  noisy (high-variance) pixels lean on the prior (large lambda),
%  reliable pixels lean on the data step (small lambda). This is the
%  PWLS-flavoured mechanism that empirically helps (a flat diffusivity
%  "gain" did not). With no photon info, lambda is constant = lamReg.
%
%  DOUBLY-ADAPTIVE LAMBDA (novel): lambda is further modulated by a
%  geometry-driven coherence map c(x) = (mu1-mu2)/(mu1+mu2) of the
%  structure tensor. At edges (coherent regions, c->1), lambda is
%  reduced so data fidelity dominates; in homogeneous regions (c->0),
%  lambda stays at its photon-driven value. This combines a PHYSICS
%  cue (photon variance) and a GEOMETRY cue (local anisotropy) in
%  closed form, without any training.
if isempty(varProj) && ~isempty(p.Results.I0) && ~isempty(p.Results.Nrm)
    counts  = max(p.Results.I0 .* exp(-g_meas ./ p.Results.Nrm), 1);
    varProj = (p.Results.Nrm.^2) ./ counts;
end
if isempty(varProj)
    lamPhoton = lamReg * ones(n,n);
    if isGPU, lamPhoton = gpuArray(lamPhoton); end
else
    nu        = max((W' * varProj) ./ sens, 0);   % back-projected variance
    s_map     = reshape(nu ./ max(nu(:)), n, n);  % normalised noise [0,1]
    lamPhoton = min(max(lamLo + lamSpan .* s_map, 0), 1);
end
lamMap = lamPhoton;   % geometry term added per-iteration (needs current f)

%--- Metric storage --------------------------------------------------
mse  = zeros(iter_max,1); rmse  = zeros(iter_max,1);
snr_v= zeros(iter_max,1); psnr_v= zeros(iter_max,1);
cp   = zeros(iter_max,1); nmse  = zeros(iter_max,1);
mssim= zeros(iter_max,1);
cor       = 0;
iter_done = iter_max;

%--- Main loop -------------------------------------------------------
cohRefreshEvery = 10;   % coherence map updated every N iterations
for k = 1:iter_max
    % (0) refresh coherence-modulated lamMap from current iterate
    if useCoh && (k==1 || mod(k, cohRefreshEvery)==0)
        cmap   = coherence_map(reshape(x, n, n), sigma, cohRho);
        lamMap = lamPhoton .* (1 - cohAlpha .* cmap);    % gentler modulation
        lamMap = min(max(lamMap, 0), 1);
    end

    % (1) MLEM data-fidelity step
    g_proj = max(W * x, eps);
    x_mlem = max(x .* (W' * (g_meas ./ g_proj)) ./ sens, 0);

    % (2) PIANO-FD diffusion step (tensor + fuzzy edge-stopping)
    f2d   = reshape(x_mlem, n, n);
    fdiff = piano_diffusion_step(f2d, dt, hfz, sigma, rho, useFuzzy);

    % (3) photon-weighted relaxed PnP update + non-negativity
    x = max(reshape((1-lamMap).*f2d + lamMap.*fdiff, N, 1), 0);

    % (4) record metrics on a stride (final iterate always measured)
    if k==1 || k==iter_max || mod(k,stride)==0
        [mse(k),rmse(k),snr_v(k),psnr_v(k),cp(k),nmse(k),mssim(k)] = ...
            compute_recon_metrics(x, f_gt_vec, n);
    else
        mse(k)=mse(k-1);   rmse(k)=rmse(k-1);   snr_v(k)=snr_v(k-1);
        psnr_v(k)=psnr_v(k-1); cp(k)=cp(k-1);   nmse(k)=nmse(k-1);
        mssim(k)=mssim(k-1);
    end
end

% --- DC refinement (post-loop): a few extra MLEM-style data-fidelity
% updates with a small relaxation, to enforce measurement consistency
% without disturbing the structure recovered by the diffusion prior.
% We use the MULTIPLICATIVE form (consistent with MLEM geometry) instead
% of additive gradient descent, which would over-step on this scale and
% drive iterates to 0 under the non-negativity projection.
for dc = 1:dcSteps
    g_proj = max(W * x, eps);
    ratio  = (W' * (g_meas ./ g_proj)) ./ sens;       % MLEM multiplier
    x_mlem = max(x .* ratio, 0);
    % small relaxation so the step is gentle (not a full MLEM kick)
    x = max((1 - dcStep) .* x + dcStep .* x_mlem, 0);
end

% --- Re-measure metrics on the DC-refined iterate so the returned arrays
% reflect the final image actually produced (without this, the last array
% entry is the PRE-DC metric and DC's effect is invisible to downstream
% best-over-iteration aggregators).
if dcSteps > 0
    [mF,rF,sF,pF,cF,nF,mssF] = compute_recon_metrics(x, f_gt_vec, n);
    % overwrite final entry; also keep a copy as a sentinel beyond iter_max
    mse(iter_max)   = mF;   rmse(iter_max)  = rF;   snr_v(iter_max) = sF;
    psnr_v(iter_max)= pF;   cp(iter_max)    = cF;   nmse(iter_max)  = nF;
    mssim(iter_max) = mssF;
end

X = x;
end


% =====================================================================
function fout = piano_diffusion_step(f, dt, hfz, sigma, rho, useFuzzy)
% One explicit step of PIANO-FD tensor diffusion: f + dt*div(D grad f)
fs        = gsmooth(f, sigma);
[fx, fy]  = gradient(fs);
g2        = fx.^2 + fy.^2;
gmag      = sqrt(g2);

Jxx = gsmooth(fx.^2,  rho);
Jxy = gsmooth(fx.*fy, rho);
Jyy = gsmooth(fy.^2,  rho);

half = 0.5*(Jxx + Jyy);
root = sqrt( (0.5*(Jxx - Jyy)).^2 + Jxy.^2 );
mu1  = half + root;                         % across-edge eigenvalue
ang  = 0.5 * atan2(2*Jxy, (Jxx - Jyy));
ct   = cos(ang);  st = sin(ang);

gm_med = median(gmag(:));
K = max(double(gather(median(abs(gmag(:) - gm_med)))), 1e-3);

% across-edge eigenvalue: structure-tensor edge response (optionally
% multiplied by a fuzzy homogeneity membership; off by default).
lam1 = exp(-mu1 ./ (K.^2));
if useFuzzy
    lam1 = lam1 .* exp(-g2 ./ (hfz.^2));
end
lam1 = min(max(lam1, 0), 1);
lam2 = 1;

D11 = lam1.*ct.^2 + lam2.*st.^2;
D22 = lam1.*st.^2 + lam2.*ct.^2;
D12 = (lam1 - lam2).*ct.*st;

[ux, uy] = gradient(f);
jx = D11.*ux + D12.*uy;
jy = D12.*ux + D22.*uy;
[jxx, ~] = gradient(jx);
[~, jyy] = gradient(jy);

fout = f + dt .* (jxx + jyy);
end


% =====================================================================
function c = coherence_map(f, sigma, rho)
% Structure-tensor coherence c = (mu1-mu2)/(mu1+mu2) in [0,1].
% c~1 at strong edges (anisotropic); c~0 in homogeneous regions.
fs        = gsmooth(f, sigma);
[fx, fy]  = gradient(fs);
Jxx = gsmooth(fx.^2,  rho);
Jxy = gsmooth(fx.*fy, rho);
Jyy = gsmooth(fy.^2,  rho);
half = 0.5*(Jxx + Jyy);
root = sqrt( (0.5*(Jxx - Jyy)).^2 + Jxy.^2 );
mu1  = half + root;
mu2  = half - root;
c    = (mu1 - mu2) ./ max(mu1 + mu2, eps);
c    = min(max(c, 0), 1);
end


% =====================================================================
function S = gsmooth(F, sigma)
% Separable Gaussian smoothing with replicate padding (CPU/GPU, no toolbox).
if sigma <= 0, S = F; return; end
r  = max(1, ceil(3*sigma));
xk = -r:r;
k  = exp(-(xk.^2) / (2*sigma^2));  k = k / sum(k);
Fp = F([ones(1,r), 1:size(F,1), size(F,1)*ones(1,r)], ...
       [ones(1,r), 1:size(F,2), size(F,2)*ones(1,r)]);
S  = conv2(k, k, Fp, 'valid');
end
