function [mse,rmse,snr,psnr,CP,nmse,mssim,cor ]= error_analysis(I1,I2)
%%%%%%%%%%MSE and PSNR%%%%%%%%%%%%%%%%%%%%%
[x y z]=size(I1);
%%%Q = 255;
mse= sum(sum((I2-I1) .^ 2)) / (x * y);
rmse=sqrt(mse);

% SNR ( sum of energies of original image/sum of energies of
% original-reconstructed image)
snr = SNR(I1,I2);
psnr = PSNR(I1,I2);
 
 %%%%%%%%%%%%%%%%%%%%Coorelation Parameter   -CP : metric for edge preservation%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%% I1 is the original image
%%%%%% I2 is the reconstructed/denoised image
%%%%%%Ih1=high pass filtered version of I1 
%%%%%%Ih2 =high pass filtered version of I2
%%%%%% High pass filtered version of the images are obtained via a 3x3 pixel std  approximation of the Laplacian operator
h = fspecial('laplacian');
Ih1 = imfilter(I1,h,'replicate');
Ih2 = imfilter(I2,h,'replicate');
mI1=mean2(I1);
mI2=mean2(I2);
X1=sum(sum((Ih1-mI1).* (Ih2-mI2)));
X2=sum(sum((Ih1-mI1).*(Ih1-mI1)));
X3=sum(sum((Ih2-mI2).*(Ih2-mI2)));
CP=X1./sqrt(X2.*X3); % Correlation parameter ,it should be close to unity for an optimal effect of edge preservation

%%%%%%Normalized Mean Square Error (NMSE)%%%%%%%%
nmse=((sum(sum(I2-I1) .^ 2))./ (sum(sum((I1).^2))))/ (x * y);

%%%%%%%%%%%%%%Structure Similarity Index -SSIM is used to compare the luminance ,contrast and structure of two different images I1 and I2
%I1= First image - original noisy image
%I2=Second Image - may be filtered or reconstructed iamge
% MSSIM: normalize both images to [0,1] by the reference range so the
% default dynamic range is valid, then use the simple 2-argument call
% (works across all MATLAB versions; no name-value parsing issues).
ref_max = max(double(I1(:)));
if ref_max <= 0, ref_max = 1; end
A_ss = double(I1) ./ ref_max;
B_ss = double(I2) ./ ref_max;
try
    mssim = multissim(A_ss, B_ss);
catch
    mssim = ssim(A_ss, B_ss);
end

cor = corr2(I1,I2);