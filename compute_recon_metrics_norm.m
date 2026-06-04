function [mse,rmse,snr,psnr,cp,nmse,mssim] = compute_recon_metrics_norm(X, fg, n)
%COMPUTE_RECON_METRICS_NORM  Min-max normalise BOTH recon and GT to [0,1]
%   then compute the common metric set. Ensures all methods are scored on
%   the same scale (avoids cross-method ranking artifacts).
    x  = double(gather(X(:))); x(~isfinite(x)) = 0;
    f  = double(gather(fg(:)));
    f  = (f - min(f)) / max(eps, max(f) - min(f));
    x  = (x - min(x)) / max(eps, max(x) - min(x));
    [mse,rmse,snr,psnr,cp,nmse,mssim] = compute_recon_metrics(x, f, n);
end
