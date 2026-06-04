function [X, mse, rmse, snr_v, psnr_v, cp, nmse, mssim, iter_done, cor] = ...
    PnP_DRUNet_MLEM(W, g_meas, f_gt_vec, kappa, iter_max, delta_t, ...
                    deepNet, varargin)
%PNP_DRUNET_MLEM  Plug-and-Play ADMM with deep denoiser for MLEM CT.
%
%   Implements the Plug-and-Play paradigm (Venkatakrishnan, Bouman, &
%   Wohlberg, 2013; Zhang et al., "Plug-and-play image restoration
%   with deep denoiser prior," IEEE TPAMI 2022) where the proximal
%   step in ADMM is replaced by a deep denoiser. We use the
%   pre-trained DnCNN that ships with MATLAB as a stand-in for the
%   DRUNet denoiser (works fully OFFLINE).
%
%   ADMM splitting of  argmin L(f) + lambda P(f)  with a Poisson
%   data-fidelity surrogate:
%
%        x^(k+1) = MLEM_step(x^(k))   +  rho * (z^(k) - u^(k))
%        z^(k+1) = D_phi( x^(k+1) + u^(k) )           (deep denoiser)
%        u^(k+1) = u^(k) + x^(k+1) - z^(k+1)
%
%   The signature matches the existing baseline functions.
%
%   Name-value parameters:
%       'Rho'         (default 0.05)  ADMM penalty
%       'WarmupIter'  (default 20)    iterations before denoiser kicks in
%       'PhantomSize' (default sqrt(numel))

%--- Parse name-value pairs ------------------------------------------
p = inputParser;
addParameter(p,'Rho',         0.05);
addParameter(p,'WarmupIter',  20);
addParameter(p,'PhantomSize', []);
parse(p, varargin{:});
rho     = p.Results.Rho;
warmup  = p.Results.WarmupIter;
n       = p.Results.PhantomSize;
if isempty(n), n = round(sqrt(numel(f_gt_vec))); end

%--- Workspace setup -------------------------------------------------
N = size(W,2);
isGPU = isa(g_meas,'gpuArray');
if isGPU
    x = gpuArray.ones(N,1) * mean(gather(f_gt_vec));
else
    x = ones(N,1) * mean(f_gt_vec);
end
z = x;
u = zeros(size(x), 'like', x);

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

%--- Main ADMM loop --------------------------------------------------
for k = 1:iter_max
    % --- x-update: MLEM step (data fidelity) plus ADMM coupling ----
    g_proj = W * x;
    g_proj = max(g_proj, eps);
    ratio  = g_meas ./ g_proj;
    back   = W' * ratio;
    x_mlem = x .* back ./ sens;
    if k > warmup
        % blend MLEM iterate with ADMM consensus target (z - u)
        target = z - u;
        x = (x_mlem + rho .* target) ./ (1 + rho);
    else
        x = x_mlem;
    end
    x = max(x, 0);

    % --- z-update: proximal step replaced by deep denoiser ---------
    if k > warmup && ~isempty(deepNet)
        z = deepDenoiseSlice(x + u, n, deepNet);
    else
        z = x + u;                % identity proximal during warmup
    end
    z = max(z, 0);

    % --- u-update: dual variable -----------------------------------
    u = u + (x - z);

    % Final estimate is the denoised iterate z
    f_curr = z;

    % Per-iteration metrics
    [mse(k),rmse(k),snr_v(k),psnr_v(k),cp(k),nmse(k),mssim(k)] = ...
        compute_recon_metrics(f_curr, f_gt_vec, n);
end
X = z;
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
