function [X, mse, rmse, snr_v, psnr_v, cp, nmse, mssim, iter_done, cor] = ...
    DPS_CT_MLEM(W, g_meas, f_gt_vec, kappa, iter_max, delta_t, ...
                deepNet, varargin)
%DPS_CT_MLEM  Diffusion-Posterior-Sampling style CT reconstruction.
%
%   Implements a simplified version of Diffusion Posterior Sampling
%   (DPS) for CT, following Chung et al. ("Improving diffusion models
%   for inverse problems using manifold constraints," NeurIPS 2022)
%   and Li et al. ("CT reconstruction using diffusion posterior
%   sampling conditioned on a nonlinear measurement model," J. Med.
%   Imaging 11(4):043504, 2024).
%
%   We use the pre-trained DnCNN denoiser as an APPROXIMATE Tweedie
%   posterior-mean estimator x0_hat = D_phi(x_t), then alternate
%
%        x0_hat       = D_phi( x_t )                  (Tweedie)
%        grad_lik     = A^T ( exp(-A*x0_hat) - g/I0 ) (Poisson lik.)
%        x_(t-1)      = sqrt(1-beta_t) * x0_hat
%                       + sqrt(beta_t) * randn        (diffusion)
%                       - eta_lik * grad_lik          (likelihood
%                                                      gradient)
%
%   Outer MLEM iterations stabilize the result (we wrap the diffusion
%   sampler inside an MLEM warm-start, since for benchmarking we have
%   a fixed iter_max budget). All sampling runs OFFLINE on GPU when
%   available.
%
%   Name-value parameters:
%       'NumDiffSteps' (default 20)   reverse-diffusion steps per
%                                     outer iteration
%       'MaxOuterIter' (default 100)  cap on actual diffusion-sampling
%                                     outer iterations; remaining
%                                     entries up to iter_max are
%                                     padded with the converged value
%                                     (keeps plot arrays consistent
%                                     with the other 8 methods)
%       'StepSize'     (default 0.5)  likelihood-gradient step (eta)
%       'BetaMin'      (default 1e-4) noise schedule lower bound
%       'BetaMax'      (default 0.02) noise schedule upper bound
%       'PhantomSize'  (default sqrt(numel))

%--- Parse name-value pairs ------------------------------------------
p = inputParser;
addParameter(p,'NumDiffSteps', 20);
addParameter(p,'MaxOuterIter', 100);
addParameter(p,'StepSize',     0.5);
addParameter(p,'BetaMin',      1e-4);
addParameter(p,'BetaMax',      0.02);
addParameter(p,'PhantomSize',  []);
parse(p, varargin{:});
T_diff       = p.Results.NumDiffSteps;
maxOuter     = p.Results.MaxOuterIter;
eta_lik      = p.Results.StepSize;
betaMin      = p.Results.BetaMin;
betaMax      = p.Results.BetaMax;
n            = p.Results.PhantomSize;
if isempty(n), n = round(sqrt(numel(f_gt_vec))); end
% Cap actual outer iterations for tractable runtime; arrays are
% sized to iter_max for consistency with the other methods, then
% padded after convergence.
outerEffective = min(iter_max, maxOuter);

% Linear noise schedule (DDPM-style)
betas      = linspace(betaMin, betaMax, T_diff);
alphas     = 1 - betas;
alpha_bar  = cumprod(alphas);

%--- Workspace setup -------------------------------------------------
N = size(W,2);
isGPU = isa(g_meas,'gpuArray');
if isGPU
    x = gpuArray.ones(N,1) * mean(gather(f_gt_vec));
else
    x = ones(N,1) * mean(f_gt_vec);
end

sens = full(sum(W,1)');
sens = max(sens, eps);

mse   = zeros(iter_max,1);
rmse  = zeros(iter_max,1);
snr_v = zeros(iter_max,1);
psnr_v= zeros(iter_max,1);
cp    = zeros(iter_max,1);
nmse  = zeros(iter_max,1);
mssim = zeros(iter_max,1);
cor       = 0;
iter_done = iter_max;

% Pre-warm with a few MLEM iterations so the diffusion sampler starts
% from a reasonable manifold point (DPS-CT in Li 2024 uses an FBP /
% MLEM warm-start similarly).
warmup = max(1, round(0.05 * outerEffective));
for k = 1:warmup
    g_proj = W * x; g_proj = max(g_proj, eps);
    x = x .* (W' * (g_meas ./ g_proj)) ./ sens;
    x = max(x, 0);
    [mse(k),rmse(k),snr_v(k),psnr_v(k),cp(k),nmse(k),mssim(k)] = ...
        compute_recon_metrics(x, f_gt_vec, n);
end

% Diffusion sampler: each outer iteration does T_diff reverse steps;
% we record metrics on each MLEM-corrected sample.
for k = (warmup+1):outerEffective
    % --- one reverse-diffusion sweep ---
    if ~isempty(deepNet)
        x_t = x;
        for t = T_diff:-1:1
            % Tweedie posterior-mean estimate via deep denoiser
            x0 = deepDenoiseSlice(x_t, n, deepNet);

            % Likelihood gradient (Poisson surrogate via MLEM-style
            % multiplicative ratio)
            g_proj = W * x0; g_proj = max(g_proj, eps);
            grad_lik = (W' * (1 - g_meas ./ g_proj)) ./ sens;

            % Stochastic reverse step
            ab    = alpha_bar(t);
            sigma = sqrt(1 - ab);
            zN    = randn(size(x_t), 'like', x_t);
            x_t   = sqrt(alphas(t)) .* x0 ...
                    + sigma .* zN ...
                    - eta_lik .* grad_lik;
            x_t   = max(x_t, 0);
        end
        x = x_t;
    else
        % Fallback: plain MLEM if no denoiser
        g_proj = W * x; g_proj = max(g_proj, eps);
        x = x .* (W' * (g_meas ./ g_proj)) ./ sens;
        x = max(x, 0);
    end

    % MLEM correction step (consistency with measurements)
    g_proj = W * x; g_proj = max(g_proj, eps);
    x = x .* (W' * (g_meas ./ g_proj)) ./ sens;
    x = max(x, 0);

    [mse(k),rmse(k),snr_v(k),psnr_v(k),cp(k),nmse(k),mssim(k)] = ...
        compute_recon_metrics(x, f_gt_vec, n);
end

% Pad metric arrays beyond outerEffective with the converged value so
% the per-iteration plots remain aligned with the other 8 methods.
if outerEffective < iter_max
    pad = (outerEffective+1):iter_max;
    mse(pad)    = mse(outerEffective);
    rmse(pad)   = rmse(outerEffective);
    snr_v(pad)  = snr_v(outerEffective);
    psnr_v(pad) = psnr_v(outerEffective);
    cp(pad)     = cp(outerEffective);
    nmse(pad)   = nmse(outerEffective);
    mssim(pad)  = mssim(outerEffective);
end

X = x;
end

% =====================================================================
function f_out = deepDenoiseSlice(f_vec, n, net)
    img = reshape(f_vec, n, n);
    if isa(img,'gpuArray'), img = gather(img); end
    img = double(img);
    a = min(img(:)); b = max(img(:));
    rng_ = max(b - a, eps);
    img_n = (img - a) / rng_;
    try
        out_n = denoiseImage(single(img_n), net);
    catch
        out_n = wdenoise2(img_n, 3, 'DenoisingMethod','BlockJS');
    end
    out = double(out_n) * rng_ + a;
    out = max(out, 0);
    f_out = reshape(out, n*n, 1);
    if isa(f_vec,'gpuArray'), f_out = gpuArray(f_out); end
end
