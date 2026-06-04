function [mse_v, rmse_v, snr_v, psnr_v, cp_v, nmse_v, mssim_v] = ...
                            compute_recon_metrics(f_recon_vec, f_gt_vec, n)
%COMPUTE_RECON_METRICS  Compute per-iteration quality metrics.
%
%   [mse, rmse, snr, psnr, cp, nmse, mssim] = compute_recon_metrics(...
%       f_recon_vec, f_gt_vec, n) returns scalar values of all seven
%   metrics for one reconstruction iterate. Inputs may live on CPU or
%   GPU (gpuArray). All outputs are SCALAR (gathered to CPU).
%
%   PSNR uses I_max = max(f_gt_vec) so the dynamic-range convention
%   matches the actual phantom intensity range.

    f_recon = gather(double(f_recon_vec(:)));
    f_gt    = gather(double(f_gt_vec(:)));

    err   = f_recon - f_gt;
    mse_v = mean(err.^2);
    rmse_v = sqrt(mse_v);

    sig_pwr = mean(f_gt.^2);
    snr_v   = 10*log10(sig_pwr / max(mse_v, eps));

    Imax    = max(f_gt(:));
    if Imax <= 0, Imax = 1; end
    psnr_v  = 10*log10(Imax^2 / max(mse_v, eps));

    % Pearson correlation parameter
    fgt_c = f_gt   - mean(f_gt);
    fr_c  = f_recon - mean(f_recon);
    denom = sqrt(sum(fgt_c.^2) * sum(fr_c.^2));
    cp_v  = sum(fgt_c .* fr_c) / max(denom, eps);

    % Normalized MSE
    nmse_v = mse_v / max(mean(f_gt.^2), eps);

    % MSSIM via Image Processing Toolbox; falls back to plain SSIM.
    A = reshape(f_recon, n, n);
    B = reshape(f_gt,    n, n);
    try
        mssim_v = multissim(A, B);
    catch
        mssim_v = ssim(A, B);
    end
end
