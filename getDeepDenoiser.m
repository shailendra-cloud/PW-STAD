function net = getDeepDenoiser()
%GETDEEPDENOISER Load the pre-trained DnCNN denoiser (offline).
%   NET = getDeepDenoiser() returns the DnCNN deep network shipped with
%   the Deep Learning Toolbox + Image Processing Toolbox. The network
%   is cached in a persistent variable so subsequent calls are
%   essentially free. If the toolboxes are missing, returns [].
%
%   Trained for grayscale Gaussian denoising (Zhang et al., 2017,
%   "Beyond a Gaussian Denoiser: Residual Learning of Deep CNN for
%   Image Denoising," IEEE TIP 26(7):3142-3155). Used here as the deep
%   denoiser backbone for the three SOTA methods (RED-CNN, PnP-DRUNet,
%   DPS-CT). The network runs on GPU automatically when available.

    persistent cachedNet
    if ~isempty(cachedNet)
        net = cachedNet;
        return;
    end
    try
        cachedNet = denoisingNetwork('DnCNN');
        net = cachedNet;
        fprintf('   DnCNN denoiser loaded.\n');
    catch ME
        warning('getDeepDenoiser:Unavailable', ...
                'Could not load DnCNN: %s', ME.message);
        net = [];
    end
end
