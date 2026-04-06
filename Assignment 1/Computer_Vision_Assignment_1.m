% --------------- Load & Preprocess Images ----------------------------
clc; clear; close all;  % Clear the workspace, command window, and close all figures

% Define the folder containing the image dataset
dataFolder = 'ball_frames/';

% Retrieve a list of all PNG files in the specified folder
allFiles = dir(fullfile(dataFolder, '*.png'));

% Initialize empty cell arrays to store image filenames
imageFiles = {};  % Stores RGB image filenames
maskFiles = {};   % Stores ground-truth mask filenames

% Iterate through all detected files and classify them
for i = 1:length(allFiles)
    fileName = allFiles(i).name;
    
    if endsWith(fileName, '_GT.png')  
        % Ground-truth masks have "_GT.png" in their filename
        maskFiles{end+1} = fileName;
    else  
        % Otherwise, consider it as an original RGB image
        imageFiles{end+1} = fileName;
    end
end

% Ensure images and masks are sorted correctly for proper pairing
imageFiles = sort(imageFiles);
maskFiles = sort(maskFiles);

% Count the total number of images
numImages = length(imageFiles);

% Preallocate an array to store Dice Similarity Coefficient (DSC) scores
dscScores = zeros(numImages, 1);

% Define and create an output folder to store segmentation results
outputFolder = 'segmented_results/';
if ~exist(outputFolder, 'dir')
    mkdir(outputFolder);  % Create the folder if it does not exist
end

%---------------------- Image Segmentation Algorithm ---------------------
for i = 1:numImages
    % Read the RGB image and corresponding ground-truth mask
    img = imread(fullfile(dataFolder, imageFiles{i}));
    gt_mask = imread(fullfile(dataFolder, maskFiles{i}));

    % Apply Gaussian blur to reduce noise while preserving edges
    img_smooth = imgaussfilt(img, 1.8);  % Sigma value controls the smoothing intensity

    % Convert the smoothed RGB image to HSV color space
    hsv_img = rgb2hsv(img_smooth);

    % Extract individual HSV channels
    hue_channel = hsv_img(:,:,1);  % Hue component (color information)
    sat_channel = hsv_img(:,:,2);  % Saturation component (intensity of color)
    val_channel = hsv_img(:,:,3);  % Brightness component (light intensity)

    % Define color thresholding range to isolate the ball
    ballMask = (hue_channel > 0.015 & hue_channel < 0.25) & ...  % Select ball's hue range
               (sat_channel > 0.3 & sat_channel < 1.0) & ...      % Select saturation range to remove background
               (val_channel > 0.4);  % Ensure sufficient brightness

    % Convert image to grayscale for additional processing
    gray_img = rgb2gray(img_smooth);  

    % Enhance contrast using adaptive histogram equalization
    gray_img = adapthisteq(gray_img, 'ClipLimit', 0.03, 'Distribution', 'rayleigh');

    % Apply median filtering to further reduce noise while retaining edges
    gray_img = medfilt2(gray_img, [5 5]);  % 5x5 median filter

    % Perform edge detection using multiple methods
    edgeCanny = edge(gray_img, 'Canny', [0.02 0.12]);  % Canny edge detection
    edgeSobel = edge(gray_img, 'Sobel', 0.01);  % Sobel edge detection

    % Combine edge maps to improve edge visibility
    edgeMask = edgeCanny | edgeSobel;

    % Perform morphological operations to clean and refine edge mask
    edgeMask = imopen(edgeMask, strel('disk', 2));  % Remove small noise
    edgeMask = imclose(edgeMask, strel('disk', 4));  % Close small gaps in edges

    % Dilate edges to connect broken contours
    edgeMask = imdilate(edgeMask, strel('disk', 6));

    % Further refine edges by closing gaps in contours
    edgeMask = imclose(edgeMask, strel('disk', 8));

    % Combine edge-based segmentation with color-based segmentation
    ballMask = ballMask | (edgeMask & ballMask);

    % Compute the total number of pixels in the image
    imageArea = numel(ballMask);

    % -------- Further Morphological Processing --------
    % Step 1: Remove small noise artifacts
    ballMask = imopen(ballMask, strel('disk', 3));

    % Step 2: Close small holes inside detected ball regions
    ballMask = imclose(ballMask, strel('disk', 6));

    % Step 3: Fill remaining holes within the detected object
    ballMask = imfill(ballMask, 'holes');

    % Step 4: Remove small objects below a dynamically computed threshold
    noiseThreshold = round(imageArea * 0.0005);  
    ballMask = bwareaopen(ballMask, noiseThreshold);

    % Additional filling of small holes and removal of tiny objects
    ballMask = imfill(ballMask, 'holes');  
    noiseThreshold = round(imageArea * 0.0005);  % Dynamic noise threshold
    ballMask = bwareaopen(ballMask, noiseThreshold);  % Remove small objects

    % Save the final segmented mask in the output folder
    imwrite(ballMask, fullfile(outputFolder, imageFiles{i}));

    % Convert ground-truth mask to binary format if necessary
    if size(gt_mask,3) == 3  % If it's a color mask
        gt_mask = rgb2gray(gt_mask);  % Convert to grayscale
    end
    gt_mask = imbinarize(gt_mask);  % Convert grayscale to binary mask

    % Compute Dice Similarity Coefficient (DSC) for segmentation accuracy
    intersection = sum(sum(ballMask & gt_mask));  % Count overlapping pixels
    totalPixels = sum(sum(ballMask)) + sum(sum(gt_mask));  % Sum of both masks
    if totalPixels == 0
        dsc = 1;  % If both masks are empty, DSC is perfect
    else
        dsc = (2 * intersection) / totalPixels; % Compute DSC score
    end
    dscScores(i) = dsc;  % Store the DSC score

    % Display progress update in command window
    fprintf('Processed image %d/%d - DSC: %.4f\n', i, numImages, dsc);
end

%---------------------- Compute & Plot DSC Scores -------------------------
% Calculate Mean & Standard Deviation of DSC scores
meanDSC = mean(dscScores);
stdDSC = std(dscScores);
fprintf('Mean DSC: %.4f\n', meanDSC);
fprintf('Standard Deviation: %.4f\n', stdDSC);

% Create a bar chart to visualize the segmentation performance
figure;
bar(dscScores);
xlabel('Image Index');  % X-axis label (image index)
ylabel('Dice Similarity Score');  % Y-axis label (DSC score)
title('Segmentation Performance (DSC)');  % Chart title
grid on;  % Add grid for better readability

%------------------- Identify & Display Best & Worst Results --------------
% Find best and worst DSC results
[sortedDSC, idx] = sort(dscScores, 'descend');  % Sort scores in descending order
bestImages = idx(1:5);   % Get indices of top 5 best segmentations
worstImages = idx(end-4:end);  % Get indices of 5 worst segmentations

% Create a figure to display best and worst segmentation results
figure;
for j = 1:5
    % Best results (Top Row: Original, Below: Mask)
    subplot(4,5,j); % Top row - Original RGB image
    bestOrig = imread(fullfile(dataFolder, imageFiles{bestImages(j)}));
    imshow(bestOrig);
    title(sprintf('Best %d\n%s', j, imageFiles{bestImages(j)}), 'Interpreter', 'none');

    subplot(4,5,j+5); % Second row - Segmented Mask
    bestMask = imread(fullfile(outputFolder, imageFiles{bestImages(j)}));
    imshow(bestMask);
    title(sprintf('(%.2f)', sortedDSC(j)));

    % Worst results (Third Row: Original, Below: Mask)
    subplot(4,5,j+10); % Third row - Original RGB image
    worstOrig = imread(fullfile(dataFolder, imageFiles{worstImages(j)}));
    imshow(worstOrig);
    title(sprintf('Worst %d\n%s', j, imageFiles{worstImages(j)}), 'Interpreter', 'none');

    subplot(4,5,j+15); % Fourth row - Segmented Mask
    worstMask = imread(fullfile(outputFolder, imageFiles{worstImages(j)}));
    imshow(worstMask);
    title(sprintf('(%.2f)', sortedDSC(end-5+j)));
end


