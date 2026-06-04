function [image, mse, rmse, snr, psnr, cp, nmse, mssim, iter, cor ]  = ...
    MRP(weights , projections , true_image , kappa , iter_max , delta_t, control , input)

% MRP with optional AD regularization:
% control = 2 -> pure MRP
% control = 1 -> MRP + AD

% GPU-safety: gather gpuArray inputs to CPU (sparse-gpuArray ops and CPU
% helpers corr2/ssim are not GPU-compatible). Baselines run on CPU.
weights = gather(weights); projections = gather(projections); true_image = gather(true_image);

true_image = double(true_image);

num_pixels   = numel(true_image);
phantom_size = round(sqrt(num_pixels));
if phantom_size^2 ~= num_pixels
    error('MRP: true_image has %d elements, not a perfect square.', num_pixels);
end

true_image_vec = reshape(true_image, [phantom_size^2, 1]);
true_image_2d  = reshape(true_image_vec, [phantom_size, phantom_size]);

option     = 2;
iterations = 3;

beta  = 0.25;

image_0 = ones(size(true_image_vec));

if input == 1 && exist('SART_only','file')
    image_0 = SART_only(weights , projections , true_image_vec , 10  , kappa);
end

image = image_0;

snr_old = 0;
snr_new = 0;

mse   = zeros(iter_max+1,1);
rmse  = zeros(iter_max+1,1);
snr   = zeros(iter_max+1,1);
psnr  = zeros(iter_max+1,1);
cp    = zeros(iter_max+1,1);
nmse  = zeros(iter_max+1,1);
mssim = zeros(iter_max+1,1);
cor   = zeros(iter_max+1,1);

curr_image = reshape(image_0 , [ phantom_size  phantom_size ] );
[mse(1),rmse(1),snr(1),psnr(1),cp(1),nmse(1),mssim(1),cor(1)] = ...
    error_analysis(true_image_2d, curr_image);

for iter = 1:iter_max
    
    var_1  = weights * image;
    var_11 = var_1 + 1e-4;
    
    var_2 = projections ./ var_11;
    var_3 = weights' * var_2;
    
    var_4 = (sum(weights,1))';
    
    image_2d = reshape(image , phantom_size , phantom_size);
    med      = medfilt2(image_2d,[3 3]);
    med      = med + 1e-4;
    var_5    = ( image_2d - med )./med;
    var_5    = var_5(:);
    
    var_6  = beta * var_5;
    var_7  = var_4 + var_6;
    var_71 = var_7 + 1e-4;
    
    image = (image .* var_3) ./ var_71;
    
    if control == 1
        % MRP + AD
        L1 = reshape(image , [phantom_size , phantom_size] );
        L2 = anisodiff2D( L1 , iterations ,delta_t ,kappa , option );
        image   = reshape( L2 , [phantom_size^2 , 1] );
        snr_new = SNR( true_image_2d, L2);
        [mse(iter+1),rmse(iter+1),snr(iter+1),psnr(iter+1),cp(iter+1), ...
         nmse(iter+1),mssim(iter+1),cor(iter+1)] = error_analysis(true_image_2d, L2);
        
    elseif control == 2
        % pure MRP
        L2 = reshape(image , [phantom_size , phantom_size] );
        snr_new = SNR( true_image_2d, L2);
        [mse(iter+1),rmse(iter+1),snr(iter+1),psnr(iter+1),cp(iter+1), ...
         nmse(iter+1),mssim(iter+1),cor(iter+1)] = error_analysis(true_image_2d, L2);
    end
    
    snr_old = snr_new; %#ok<NASGU>
end

end