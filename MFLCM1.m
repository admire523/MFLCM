function response = run_MFLCM(img)

    params.scales_config = {[3 1 1.0], [5 3 1.5], [9 5 2.5]};
    params.epsilon = 1e-7;       
    params.c_mu = 1;             
    
 
    params.w_r = 0.25; 
    params.w_h = 0.5;
    params.w_g = 0.25;
    params.eta = 1.0;   
    params.delta = 4.0; 
    params.alpha = 0.5;
    params.final_map_gamma = 3.0; 
    params.post_threshold_k = 2; 
    if size(img, 3) > 1, img_gray = rgb2gray(img); else, img_gray = img; end
    img_double = im2double(img_gray);
    img_norm = (img_double - min(img_double(:))) / (max(img_double(:)) - min(img_double(:)) + eps);

    scales_config = params.scales_config;
    num_scales = length(scales_config);
    Final_maps_all_scales = zeros([size(img_double), num_scales]);
    for s = 1:num_scales
        win_size_vec = scales_config{s}(1);
        center_size_vec = scales_config{s}(2);
        sigma = scales_config{s}(3);
        
        gauss_filter = fspecial('gaussian', [win_size_vec, win_size_vec], sigma);
        I_gaus = imfilter(img_double, gauss_filter, 'replicate');
        if ~exist('create_nine_cell_masks', 'file'), error('辅助函数 create_nine_cell_masks.m 未找到。'); end
        masks = create_nine_cell_masks(win_size_vec, center_size_vec);
        surround_indices_mask = 2:9;
        surround_medians = zeros([size(img_double), 8]);
        
        for idx = 1:length(surround_indices_mask)
            mask_idx = surround_indices_mask(idx);
            current_mask = masks{mask_idx};
            num_pixels = sum(current_mask(:));
            if num_pixels > 0
                median_idx = ceil(num_pixels / 2);
                surround_medians(:,:,idx) = ordfilt2(I_gaus, median_idx, current_mask);
            else, surround_medians(:,:,idx) = 0; end
        end
        
       
        BE_robust = max(surround_medians, [], 3);
       
        diff_val = I_gaus - BE_robust;
        diff_val(diff_val < 0) = 0; 
  
        SLCM_r_unnormalized = (I_gaus ./ (BE_robust + params.epsilon)) .* diff_val;
        Signal_Term = norm_map(SLCM_r_unnormalized, params.epsilon);

   
        mu_map = calculate_reconstructed_adaptive_mu(I_gaus, win_size_vec, params);
        Weight_Term = calculate_weight_term(mu_map, I_gaus, win_size_vec, masks, params);
        
        Saliency_raw = Signal_Term .* Weight_Term;
        
        Saliency_weighted = Saliency_raw .* img_norm;
        
        Saliency_enhanced = Saliency_weighted .^ params.final_map_gamma;
        
        Final_maps_all_scales(:,:,s) = norm_map(Saliency_enhanced, params.epsilon);
    end
    Final_map = max(Final_maps_all_scales, [], 3);
    

    valid_pixels = Final_map(Final_map > 1e-5);
    if ~isempty(valid_pixels)
        mu_val = mean(valid_pixels);
        sigma_val = std(valid_pixels);
      
        th = mu_val + params.post_threshold_k * sigma_val;
        
        Final_map(Final_map < th) = 0;
      
        Final_map = norm_map(Final_map, params.epsilon);
    end
    all_win_sizes = cellfun(@(c) c(1), params.scales_config);
    max_win_size = max(all_win_sizes);
    border_width = max_win_size;
    [rows, cols] = size(Final_map);
    if border_width >= floor(rows/2), border_width = floor(rows/2) - 1; end
    if border_width >= floor(cols/2), border_width = floor(cols/2) - 1; end
    
    Final_map(1:border_width, :) = 0;
    Final_map(rows-border_width+1:end, :) = 0;
    Final_map(:, 1:border_width) = 0;
    Final_map(:, cols-border_width+1:end) = 0;
    
    response = Final_map;
end