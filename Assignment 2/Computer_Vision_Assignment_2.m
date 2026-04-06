%% ------------------------ Computer Vision Assignment 2 ------------------------
% Feature Extraction and Object Tracking

clear all; close all; clc;

%% Part 1: Feature Extraction

% ---------------------------
% 1.1 Load and Prepare Images
% ---------------------------

% Define path to folder containing image dataset
ballFramesDir = 'ball_frames/';

% Retrieve file listings for RGB images and indexed segmentation maps
rgbFiles = dir(fullfile(ballFramesDir, '*_rgb.png'));
indexedFiles = dir(fullfile(ballFramesDir, '*_indexed.png'));

% Ensure each RGB image has a corresponding indexed image
if length(rgbFiles) ~= length(indexedFiles)
    error('Number of RGB and indexed images does not match!');
end

numImages = length(rgbFiles);
numBalls = 3; % Assuming there are 3 ball types with labels 1, 2, and 3

% Initialize feature storage
shapeFeatures.solidity = zeros(numImages, numBalls);
shapeFeatures.nonCompactness = zeros(numImages, numBalls);
shapeFeatures.circularity = zeros(numImages, numBalls);
shapeFeatures.eccentricity = zeros(numImages, numBalls);

textureFeatures.asm = zeros(numImages, numBalls, 3); % 3 channels
textureFeatures.contrast = zeros(numImages, numBalls, 3);
textureFeatures.correlation = zeros(numImages, numBalls, 3);

% Texture analysis parameters
distances = 1; % Pixel distance for co-occurrence
angles = [0, 45, 90, 135]; % Angles in degrees

% ---------------------------
% 1.2 Process Each Image
% ---------------------------

for i = 1:numImages
    % Load RGB image
    rgbImg = imread(fullfile(ballFramesDir, rgbFiles(i).name));
    
    % Load indexed (ground truth) image
    indexedImg = imread(fullfile(ballFramesDir, indexedFiles(i).name));
    
    % Convert indexed image to single channel if needed
    if size(indexedImg, 3) == 3
        gtImg = indexedImg(:,:,1); % Assume red channel contains index
    else
        gtImg = indexedImg;
    end
    
    %{
    % TESTING - Verify ground truth labels
    unique_labels = unique(gtImg);
    fprintf('Image %d/%d contains labels: %s\n', i, numImages, mat2str(unique_labels'));
    %}
    
    % Loop over each ball label (1 = red, 2 = green, 3 = blue ball)
    for ballType = 1:3

        % Generate a binary mask isolating the current ball type
        mask = gtImg == ballType;
        
        % Skip this iteration if the ball is not present in this frame
        if sum(mask(:)) == 0
            continue;
        end
        
        % Apply the mask to the RGB image to extract the ball region only
        % (pixels outside the ball are set to zero)
        ballRegion = bsxfun(@times, rgbImg, cast(mask, 'like', rgbImg));
        
        % ---------------------------
        % 1.3 Calculate Shape Features
        % ---------------------------
        % Extract shape-based features for each ball region in each image
        % Features: Solidity, Non-Compactness, Circularity, and Eccentricity
        
        % Calculate region properties
        stats = regionprops(mask, 'Area', 'Perimeter', 'Solidity', 'Eccentricity');
        
        % Store shape features
        shapeFeatures.solidity(i, ballType) = stats.Solidity;
        shapeFeatures.nonCompactness(i, ballType) = (stats.Perimeter^2) / stats.Area;
        shapeFeatures.circularity(i, ballType) = (4 * pi * stats.Area) / (stats.Perimeter^2);
        shapeFeatures.eccentricity(i, ballType) = stats.Eccentricity;
        
        % ---------------------------
        % 1.4 Calculate Texture Features (Fixed Version)
        % ---------------------------

        % For each color channel (R, G, B)
        for channel = 1:3
            channelImg = ballRegion(:,:,channel);

            % Convert to double and normalize to [0,1] range
            grayImg = im2double(channelImg);

            % Handle any NaN or Inf values
            grayImg(isnan(grayImg)) = 0;
            grayImg(isinf(grayImg)) = 0;

            % Skip if image is empty or has no texture (all zeros or constant)
            if sum(grayImg(:)) == 0 || numel(unique(grayImg)) < 2
                asm = zeros(1, length(angles));
                contrast = zeros(1, length(angles));
                correlation = zeros(1, length(angles));
            else
                % Initialize texture features for this orientation
                asm = zeros(1, length(angles));
                contrast = zeros(1, length(angles));
                correlation = zeros(1, length(angles));

                % Calculate GLCM features for each orientation
                for a = 1:length(angles)
                    offset = [round(distances*cosd(angles(a))) round(distances*sind(angles(a)))];
            
                    % Ensure offset is valid (not zero and within image bounds)
                    if all(offset == 0)
                        offset = [0 1]; % Default to horizontal if zero
                    end
            
                    try
                        % Compute co-occurrence matrix and derive texture stats
                        glcm = graycomatrix(grayImg, ...
                                        'Offset', offset, ...
                                        'Symmetric', true, ...
                                        'NumLevels', 8, ...
                                        'GrayLimits', []);
                
                        stats = graycoprops(glcm, {'contrast', 'correlation', 'energy'});
                
                        asm(a) = stats.Energy;
                        contrast(a) = stats.Contrast;
                        correlation(a) = stats.Correlation;
                    catch
                        % If error occurs, use default values
                        asm(a) = 0;
                        contrast(a) = 0;
                        correlation(a) = 0;
                    end
                end
            end
    
            % Store mean texture feature values across all orientations
            textureFeatures.asm(i, ballType, channel) = mean(asm);
            textureFeatures.contrast(i, ballType, channel) = mean(contrast);
            textureFeatures.correlation(i, ballType, channel) = mean(correlation);

            %{
            % TESTING - Print feature values for debugging
            fprintf('Image %d Ball %d Channel %d - ASM=%.4f Contrast=%.4f Corr=%.4f\n', ...
                    i, ballType, channel, ...
                    textureFeatures.asm(i, ballType, channel), ...
                    textureFeatures.contrast(i, ballType, channel), ...
                    textureFeatures.correlation(i, ballType, channel));
            %}
        end 
    end
end

% ===== POST-PROCESSING VERIFICATION =====
disp('=== Final Texture Feature Summary ===');
for ballType = 1:3
    for channel = 1:3
        % Get non-zero values
        asm_data = textureFeatures.asm(:, ballType, channel);
        asm_data = asm_data(asm_data ~= 0);
        
        contrast_data = textureFeatures.contrast(:, ballType, channel);
        contrast_data = contrast_data(contrast_data ~= 0);
        
        corr_data = textureFeatures.correlation(:, ballType, channel);
        corr_data = corr_data(corr_data ~= 0);
        
        fprintf('Ball %d Channel %d: ASM (mean=%.4f), Contrast (mean=%.4f), Corr (mean=%.4f)\n', ...
                ballType, channel, ...
                mean(asm_data), mean(contrast_data), mean(corr_data));
    end
end
% ===== END VERIFICATION =====


% ---------------------------
% 1.5 Plot Feature Distributions
% ---------------------------

% Plot shape features
figure;
ballTypes = {'Ball 1', 'Ball 2', 'Ball 3'};
shapeFeatureNames = {'Solidity', 'Non-compactness', 'Circularity', 'Eccentricity'};

for i = 1:4
    subplot(2, 2, i);
    hold on;
    for ballType = 1:3
        switch i
            case 1
                data = shapeFeatures.solidity(:, ballType);
            case 2
                data = shapeFeatures.nonCompactness(:, ballType);
            case 3
                data = shapeFeatures.circularity(:, ballType);
            case 4
                data = shapeFeatures.eccentricity(:, ballType);
        end
        data = data(data ~= 0); % Remove zeros (missing balls)
        histogram(data, 'DisplayName', ballTypes{ballType});
    end
    title(shapeFeatureNames{i});
    xlabel('Feature value');
    ylabel('Frequency');
    legend;
    hold off;
end

% ---------------------------
% 1.6 Calculate Mean Shape Features
% ---------------------------

fprintf('\n=== Mean Shape Features ===\n');
shapeFeatureNames = {'Solidity', 'Non_compactness', 'Circularity', 'Eccentricity'};

% Initialize storage for means
meanShapeFeatures = struct();
for feat = 1:4
    for ballType = 1:3
        switch feat
            case 1
                data = shapeFeatures.solidity(:, ballType);
            case 2
                data = shapeFeatures.nonCompactness(:, ballType);
            case 3
                data = shapeFeatures.circularity(:, ballType);
            case 4
                data = shapeFeatures.eccentricity(:, ballType);
        end
        validData = data(data ~= 0); % Remove zeros
        meanShapeFeatures.(shapeFeatureNames{feat})(ballType) = mean(validData);
    end
end

% Print results in a clean table format
fprintf('%15s | Ball 1 | Ball 2 | Ball 3\n', 'Feature');
fprintf('-----------------+--------+--------+--------\n');
for feat = 1:4
    featName = shapeFeatureNames{feat};
    fprintf('%15s | %6.4f | %6.4f | %6.4f\n', featName, ...
            meanShapeFeatures.(featName)(1), ...
            meanShapeFeatures.(featName)(2), ...
            meanShapeFeatures.(featName)(3));
end

% Plot mean values as a bar chart
figure;
for feat = 1:4
    subplot(2,2,feat);
    bar(meanShapeFeatures.(shapeFeatureNames{feat}));
    title([shapeFeatureNames{feat} ' Mean Values']);
    xticklabels(ballTypes);
    ylabel('Mean Value');
    grid on;
end

%-----------------------------TESTING-----------------------------
% Data verification
%{
disp('--- Texture Features Summary ---');
for i = 1:3
    switch i
        case 1
            data = textureFeatures.asm_red;
            name = 'ASM Red';
        case 2
            data = textureFeatures.contrast_green;
            name = 'Contrast Green';
        case 3
            data = textureFeatures.correlation_blue;
            name = 'Correlation Blue';
    end
    
    fprintf('\n%s:\n', name);
    for ballType = 1:3
        non_zero = data(data(:,ballType) ~= 0, ballType);
        fprintf('Ball %d: %d samples, mean=%.4f, unique values=%d\n', ...
                ballType, length(non_zero), mean(non_zero), numel(unique(non_zero)));
    end
end
%}
%----------------------------TESTING--------------------------------------

%% Part 2: Object Tracking with Kalman Filter

%------------ Load Tracking Data
coordinatesDir = 'coordinates/';

% Ground truth coordinates
x_gt = csvread(fullfile(coordinatesDir, 'x.csv')); 
y_gt = csvread(fullfile(coordinatesDir, 'y.csv')); 

% Noisy measurements
na = csvread(fullfile(coordinatesDir, 'na.csv')); 
nb = csvread(fullfile(coordinatesDir, 'nb.csv')); 

% Parameters
dt = 0.5;
numSteps = length(x_gt);

% Noise covariance matrices
Q = [0.16  0    0    0;
     0    0.36  0    0;
     0    0    0.16  0;
     0    0    0    0.36];

R = [0.25  0;
     0    0.25];

% Define the Kalman filter's state observation model
H = [1 0 0 0;
     0 1 0 0];

% Define the Kalman filter's state transition model
F = [1 0 dt 0;
     0 1 0 dt;
     0 0 1 0;
     0 0 0 1];

% --- Initialisation ---
% Use first 10 points to estimate initial velocity
init_samples = min(10, numSteps);

% Simple difference method with averaging
if init_samples > 1
    vx_init = mean(diff(x_gt(1:init_samples)))/dt;
    vy_init = mean(diff(y_gt(1:init_samples)))/dt;
else
    vx_init = 0;
    vy_init = 0;
end

% Initial state estimate from first measurement and average velocity
x = [na(1); nb(1); vx_init; vy_init];

% Initial covariance - higher uncertainty for velocity
P = diag([10, 10, 5, 5]);  % Higher initial uncertainty

% Initialise storage
x_est = zeros(numSteps, 1);
y_est = zeros(numSteps, 1);
errors = zeros(numSteps, 1);

% Run Kalman filter Predict-Update loop across all frames
for k = 1:numSteps
    z = [na(k); nb(k)]; % Current noisy observation
    
    % --- PREDICT STEP ---
    x_pred = F * x;
    P_pred = F * P * F' + Q;
    
    % --- UPDATE STEP ---
    S = H * P_pred * H' + R;
    K = (P_pred * H') / S;
    
    % Update state
    x = x_pred + K * (z - H * x_pred);
    P = (eye(4) - K * H) * P_pred;
    
    % Ensure P remains valid
    P = (P + P') / 2;
    [V,D] = eig(P);
    D = diag(max(diag(D), 1e-6));  % Enforce minimum eigenvalue
    P = V * D * V';
    
    % Store results
    x_est(k) = x(1);
    y_est(k) = x(2);
    
end

%% Part 3: Results
% ---------------------------
% 3.1 Calculate Error Metrics
% ---------------------------

% Ensure all vectors are column vectors
x_gt = x_gt(:);
y_gt = y_gt(:);
x_est = x_est(:);
y_est = y_est(:);
na = na(:);
nb = nb(:);

% Compute per-frame euclidean distance errors
instant_errors = sqrt((x_est - x_gt).^2 + (y_est - y_gt).^2);
noisy_errors = sqrt((na - x_gt).^2 + (nb - y_gt).^2);

% Compute RMSE for noisy vs filtered estimates
rmse_noisy = sqrt(mean(noisy_errors.^2));
rmse_est = sqrt(mean(instant_errors.^2));

% Calculate mean and standard deviation
mean_error_noisy = mean(noisy_errors);
std_error_noisy = std(noisy_errors);
mean_error_est = mean(instant_errors);
std_error_est = std(instant_errors);

% Display results
fprintf('\n=== Error Metrics ===\n');
fprintf('Noisy measurements:\n');
fprintf('  RMSE: %.4f pixels\n', rmse_noisy);
fprintf('  Mean error: %.4f pixels\n', mean_error_noisy);
fprintf('  Std deviation: %.4f pixels\n', std_error_noisy);

fprintf('\nKalman filter:\n');
fprintf('  RMSE: %.4f pixels\n', rmse_est);
fprintf('  Mean error: %.4f pixels\n', mean_error_est);
fprintf('  Std deviation: %.4f pixels\n', std_error_est);

improvement = (1 - rmse_est/rmse_noisy)*100;
fprintf('\nKalman filter improved tracking by %.2f%%\n', improvement);


% ---------------------------
% 3.2 Plot Results
% ---------------------------

% Main trajectory plot
figure;
plot(x_gt, y_gt, 'g-', 'LineWidth', 2, 'DisplayName', 'Ground Truth');
hold on;
plot(na, nb, 'r.', 'DisplayName', 'Noisy Measurements');
plot(x_est, y_est, 'b-', 'LineWidth', 1.5, 'DisplayName', 'Kalman Estimate');
xlabel('X position');
ylabel('Y position');
title('Object Tracking with Kalman Filter');
legend;
grid on;
hold off;

% Position components plot
figure;
subplot(3,1,1);
plot(1:numSteps, [x_gt, x_est, na], 'LineWidth', 1.5);
title('X Position');
legend('Ground Truth','Kalman','Noisy');
grid on;

subplot(3,1,2); 
plot(1:numSteps, [y_gt, y_est, nb], 'LineWidth', 1.5);
title('Y Position');
grid on;

% ---------------------------------------------------------------------
% Plot texture features by channel and feature type
figure;

% Channel names and colors
channels = {'Red', 'Green', 'Blue'};
colors = {'r', 'g', 'b'};

% Plot ASM, Contrast, Correlation separately
for feat = 1:3
    subplot(3,1,feat);
    hold on;
    
    % Select which feature to plot
    switch feat
        case 1
            featData = textureFeatures.asm;
            featName = 'ASM';
        case 2
            featData = textureFeatures.contrast;
            featName = 'Contrast';
        case 3
            featData = textureFeatures.correlation;
            featName = 'Correlation';
    end
    
    % Plot each ball type for each channel
    for ballType = 1:3
        for channel = 1:3
            data = featData(:, ballType, channel);
            data = data(data ~= 0);
            if ~isempty(data)
                histogram(data, 'DisplayName', sprintf('%s - %s', ballTypes{ballType}, channels{channel}), ...
                    'FaceColor', colors{channel}, 'EdgeColor', 'none', 'FaceAlpha', 0.6);
            end
        end
    end
    
    title([featName ' Features by Channel']);
    xlabel('Feature value');
    ylabel('Frequency');
    legend('Location', 'best');
    grid on;
    hold off;
end