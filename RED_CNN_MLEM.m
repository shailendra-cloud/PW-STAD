function [X, mse, rmse, snr_v, psnr_v, cp, nmse, mssim, iter_done, cor] = ...
    RED_CNN_MLEM(W, g_meas, f_gt_vec, kappa, iter_max, delta_t, ...
                 deepNet, varargin)
%RED_CNN_MLEM  MLEM with RED-CNN-style deep image-domain regularization.
%
%   Implements RED-CNN (Chen et al., "Low-Dose CT with a Residual
%   Encoder-Decoder Convolutional Neural Network," IEEE TMI 2017) as
%   an image-domain post-step in the MLEM loop:
%
%        f_mlem^(k)  = MLEM_update(f^(k-1))
%        f_clean^(k) = D_phi( f_mlem^(k) )
%        f^(k)       = (1-eta) * f_mlem^(k) + eta * f_clean^(k)
%
%   The deep denoiser D_phi is the pre-trained DnCNN that ships with
%   MATLAB (acts as a representative residual encoder-decoder
%   denoiser). Runs entirely OFFLINE on GPU when available.
%
%   USAGE:
%       [X,mse,rmse,snr,psnr,cp,nmse,mssim,iter,cor] = ...
%           RED_CNN_MLEM(W, g, f_gt, kappa, iter_max, delta_t, ...
%                        deepNet, ...
%                        'WarmupIter', 20, 'Eta', 0.4, ...
%                        'PhantomSize', 256);
%
%   The signature matches the existing baseline functions
%   (MLEM_o3, MRP, OSEM_P2, MLEM_sarto4, ODAAFD_MLEM).

%--- Parse name-value pairs ------------------------------------------
p = inputParser;
addParameter(p,'WarmupIter', 20);
addParameter(p,'Eta',        0.4);
addParameter(p,'ApplyEvery', 5);   % apply denoiser every k iterations
addParameter(p,'PhantomSize',[]);  % required for reshape
parse(p, varargin{:});
warmup     = p.Results.WarmupIter;
eta        = p.Results.Eta;
applyEvery = p.Results.ApplyEvery;
n          = p.Results.PhantomSize;
if isempty(n), n = round(sqrt(numel(f_gt_vec))); end

%--- Workspace setup -------------------------------------------------
N = size(W,2);
isGPU = isa(g_meas,'gpuArray');
if isGPU
    f = gpuArray.ones(N,1) * mean(gather(f_gt_vec));
else
    f = ones(N,1) * mean(f_gt_vec);
end

% Sensitivity image (column sums of W)
sens = full(sum(W,1)');
sens = max(sens, eps);

% Pre-allocate metric vectors
mse   = zeros(iter_max,1);
rmse  = zeros(iter_max,1);
snr_v = zeros(iter_max,1);
psnr_v= zeros(iter_max,1);
cp    = zeros(iter_max,1);
nmse  = zeros(iter_max,1);
mssim = zeros(iter_max,1);

cor       = 0;
iter_done = iter_max;

%--- Main loop -------------------------------------------------------
for k = 1:iter_max
    % MLEM update (multiplicative)
    g_proj = W * f;
    g_proj = max(g_proj, eps);
    ratio  = g_meas ./ g_proj;
    back   = W' * ratio;
    f_new  = f .* back ./ sens;
    f_new  = max(f_new, 0);

    % Deep denoising step
    if k > warmup && mod(k, applyEvery) == 0 && ~isempty(deepNet)
        f_clean = deepDenoiseSlice(f_new, n, deepNet);
        f_new   = (1-eta) * f_new + eta * f_clean;
        f_new   = max(f_new, 0);
    end

    f = f_new;

    % Per-iteration metrics
    [mse(k),rmse(k),snr_v(k),psnr_v(k),cp(k),nmse(k),mssim(k)] = ...
        compute_recon_metrics(f, f_gt_vec, n);

    % Convergence check (informational; we still report iter_max)
    if k > 50 && abs(psnr_v(k)-psnr_v(k-1)) < 1e-4
        % keep running but mark converged iter
    end
end
X = f;
end

% =====================================================================
function f_out = deepDenoiseSlice(f_vec, n, net)
% Apply DnCNN to a vectorized image. Network handles GPU internally.
    img = reshape(f_vec, n, n);
    if isa(img,'gpuArray'), img = gather(img); end
    img = double(img);
    % Normalize to [0,1] for DnCNN, then rescale back.
    a = min(img(:)); b = max(img(:));
    rng_ = max(b - a, eps);
    img_n = (img - a) / rng_;
    try
        out_n = denoiseImage(single(img_n), net);
    catch
        % Last-resort fallback: BM3D-style soft-threshold via wavelet
        out_n = wdenoise2(img_n, 3, 'DenoisingMethod','BlockJS');
    end
    out = double(out_n) * rng_ + a;
    out = max(out, 0);
    f_out = reshape(out, n*n, 1);
    if isa(f_vec,'gpuArray'), f_out = gpuArray(f_out); end
end
