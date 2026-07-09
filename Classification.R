
# Loading and Cleaning the Data

install.packages('tidyverse')
install.packages('caret')
install.packages('class')
install.packages('rpart')
install.packages('rpart.plot')
install.packages('plotly')
install.packages("randomForest")
install.packages('pheatmap')
install.packages('iml')

library(tidyverse)
library(caret)
library(class)
library(rpart)
library(rpart.plot)
library(plotly)
library(rlang)
library(readxl)
library(stringi)
library(tinytex)
library(randomForest)
library(pheatmap)
library(iml)
library(tibble)

#Load and clean data
DarwinData <- read.csv("data.csv")
DarwinData <- na.omit(DarwinData)
DarwinData$class <- as.factor(DarwinData$class)
DarwinData <- DarwinData[, -which(names(DarwinData) == "ID")]

# ------------------------
# AGGREGATE DATA 
# ------------------------
vars <- c("air_time", "gmrt_in_air", "gmrt_on_paper", "mean_acc_in_air", "mean_acc_on_paper",
          "mean_gmrt", "mean_jerk_in_air", "mean_jerk_on_paper", "mean_speed_in_air",
          "mean_speed_on_paper", "num_of_pendown", "paper_time", "pressure_mean",
          "pressure_var", "total_time", "disp_index", "max_x_extension", "max_y_extension")

aggregate_features <- function(data, base_var) {
  cols <- grep(paste0("^", base_var, "\\d+$"), names(data), value = TRUE)
  tibble(
    !!paste0(base_var, "_mean") := rowMeans(data[, cols], na.rm = TRUE),
    !!paste0(base_var, "_sd")   := apply(data[, cols], 1, sd, na.rm = TRUE),
    !!paste0(base_var, "_max")  := apply(data[, cols], 1, max, na.rm = TRUE),
    !!paste0(base_var, "_min")  := apply(data[, cols], 1, min, na.rm = TRUE)
  )
}

agg_list <- lapply(vars, function(var) aggregate_features(DarwinData, var))
agg_DarwinData <- do.call(cbind, agg_list)
agg_DarwinData$class <- DarwinData$class

# Clean-up
agg_DarwinData <- na.omit(agg_DarwinData)
agg_DarwinData$class <- as.factor(agg_DarwinData$class)

# Further clean 
agg_DarwinData <- na.omit(agg_DarwinData)
agg_DarwinData$class <- as.factor(agg_DarwinData$class)

# Split data into training and testing sets
set.seed(345)
training.samples <- createDataPartition(agg_DarwinData$class, p = 0.8, list = FALSE)
train.data <- agg_DarwinData[training.samples, ]
test.data <- agg_DarwinData[-training.samples, ]

# Ensure `train.data$class` is a factor 
train.data$class <- as.factor(train.data$class)

# ------------------------
# FULLY GROWN DECISION TREE
# ------------------------
set.seed(345)
model_full <- rpart(class ~ ., data = train.data, method = "class", control = rpart.control(cp = 0))
par(xpd = NA)
plot(model_full, uniform = TRUE, margin = 0.1)
text(model_full, use.n = TRUE, all = TRUE, cex = 0.6)

# Prune tree
printcp(model_full)
bestcp <- model_full$cptable[which.min(model_full$cptable[, "xerror"]), "CP"]
pruned_model <- prune(model_full, cp = bestcp)
par(xpd = NA)
plot(pruned_model, uniform = TRUE, margin = 0.1)
text(pruned_model, use.n = TRUE, all = TRUE, cex = 0.6)

# Evaluate pruned tree
pruned.pred <- predict(pruned_model, test.data, type = "class")
mean(pruned.pred == test.data$class)
confusionMatrix(pruned.pred, test.data$class)

# Save decision tree model
saveRDS(pruned_model, "decision_tree_pruned.rds")

# ------------------------
# TRAIN DECISION TREE WITH CROSS-VALIDATION
# ------------------------

library(caret)  # Ensure caret is loaded

train_control <- trainControl(method = "cv", number = 10)  # 10-fold cross-validation

# Train the decision tree model using caret with cross-validation
cv_model <- caret::train(class ~ ., data = train.data, method = "rpart", 
                         trControl = train_control, tuneLength = 10)

# Print the cross-validation results
print(cv_model)

# Plot the best decision tree model found from cross-validation
best_model <- cv_model$finalModel  # Get the best model from cross-validation
plot(best_model, uniform = TRUE, margin = 0.1)
text(best_model, use.n = TRUE, all = TRUE, cex = 0.6)

# ------------------------
# HYPERPARAMETER TUNING FOR DECISION TREE
# ------------------------
set.seed(345)

# Define hyperparameter tuning grid (e.g., control for complexity parameter `cp`)
tune_grid <- expand.grid(cp = seq(0.01, 0.1, by = 0.01))

# Train model with hyperparameter tuning
tune_model <- caret::train(
  class ~ .,  # Use all variables except `class` as predictors
  data = train.data,
  method = "rpart",
  trControl = train_control,
  tuneGrid = tune_grid  # Hyperparameter grid for cp
)

# Print tuned model results
print(tune_model)

# Plot the tuned model's decision tree
tuned_tree <- tune_model$finalModel
plot(tuned_tree, uniform = TRUE, margin = 0.1)
text(tuned_tree, use.n = TRUE, all = TRUE, cex = 0.6)

# ------------------------
# RANDOM FOREST
# ------------------------
library(randomForest)
library(pheatmap)
set.seed(345)
rf_model <- randomForest(class ~ ., data = train.data, ntree = 500, importance = TRUE)
rf_pred <- predict(rf_model, test.data)
rf_accuracy <- mean(rf_pred == test.data$class)
print(paste("Random Forest Accuracy:", round(rf_accuracy * 100, 2), "%"))

# Confusion Matrix Heatmap
cm <- confusionMatrix(rf_pred, test.data$class)
cm_matrix <- as.matrix(cm$table)
pheatmap(cm_matrix,
         display_numbers = TRUE,
         main = "Confusion Matrix Heatmap",
         color = colorRampPalette(c("white", "green"))(100),
         cluster_rows = FALSE,
         cluster_cols = FALSE)

# Save random forest model
saveRDS(rf_model, "rf_model.rds")

# Random Forest Feature Importance Plot
varImpPlot(rf_model, main = "Random Forest Feature Importance")

# Optional: F1 Score for additional evaluation
install.packages('MLmetrics')
library(MLmetrics)
f1 <- F1_Score(y_pred = rf_pred, y_true = test.data$class)
print(paste("F1 Score:", round(f1, 3)))

# ------------------------
# SHAP INTERPRETATION
# ------------------------
# Load libraries
library(DALEX)
library(iml)
library(dplyr)

# Prepare training data
X <- train.data[, -ncol(train.data)]  # all columns except the class
y <- train.data$class                 # target class as factor

# Fit the model if not already done
# e.g., rf_model <- randomForest(class ~ ., data = train.data)

# Create predictor object for iml for shap
predictor <- Predictor$new(
  model = rf_model,
  data = X,
  y = y,
  type = "prob",          # 'prob' for classification
  class = levels(y)[1]    # specify which class to explain if binary classification
)

# Compute SHAP values for a specific instance 
shapley <- Shapley$new(predictor, x.interest = test.data[1, -ncol(test.data)])

# Extract SHAP values
shap_values <- shapley$results

# Calculate top N features based on mean absolute SHAP value
top_n <- 10  # Adjust as needed
top_features <- shap_values %>% 
  group_by(feature) %>% 
  summarise(mean_abs_phi = mean(abs(phi))) %>% 
  arrange(desc(mean_abs_phi)) %>% 
  slice_head(n = top_n) %>% 
  pull(feature)

# Display the top features
top_features
# Filter for top features
shap_filtered <- shapley$results %>% filter(feature %in% top_features)

ggplot(shap_filtered, aes(x = reorder(feature, phi), y = phi, fill = phi)) +
  geom_bar(stat = "identity") +
  coord_flip() +  
  theme_minimal() +
  labs(title = "Top 10 SHAP Feature Contributions", x = "Feature", y = "SHAP Value")

feature_imp <- randomForest::randomForest(class ~ ., data = train.data) 

# Fit the random forest model 
rf_model <- randomForest(class ~ ., data = train.data)

# Check if importance is available in the randomForest model
if ("importance" %in% names(rf_model)) {
  # Extract feature importance from the model
  feature_importance <- data.frame(
    feature = rownames(rf_model$importance),
    importance = rf_model$importance[, 1]  
  )
  
  # Sort and filter top N features by importance
  top_n <- 10
  feature_importance <- feature_importance %>%
    arrange(desc(importance)) %>%
    slice_head(n = top_n)
  
  # Plot feature importances
  ggplot(feature_importance, aes(x = reorder(feature, importance), y = importance, fill = importance)) +
    geom_bar(stat = "identity") +
    coord_flip() +
    theme_minimal() +
    labs(title = "Top 10 Global Feature Importances", x = "Feature", y = "Importance")
} else {
  # If feature importance is not available, print an error message
  stop("Feature importance not available in the model.")
}


# Compute SHAP values for multiple observations
shap_values <- lapply(1:10, function(i) {
  s <- Shapley$new(predictor, x.interest = X[i, ])
  df <- s$results
  df$observation <- i  
  return(df)
})

# Combine the list of data frames into one
shap_df <- bind_rows(shap_values)

# Ensure the data is in the correct format: feature and SHAP value columns
str(shap_df)

# Rename columns for clarity
shap_df <- shap_df %>%
  rename(feature = "feature", value = "phi")

# Filter for the top features 
shap_df_clean <- shap_df %>%
  group_by(feature) %>%
  summarise(mean_abs_phi = mean(abs(value), na.rm = TRUE)) %>%
  top_n(10, mean_abs_phi) %>%
  pull(feature)

# Filter SHAP values for top features
shap_df_filtered <- shap_df %>%
  filter(feature %in% shap_df_clean)

# Plot SHAP values for the top features across observations
ggplot(shap_df_filtered, aes(x = feature, y = value, color = feature)) + 
  geom_boxplot() +
  theme_minimal() +
  labs(
    title = "SHAP Values for Top 10 Features Across Observations",
    x = "Feature",
    y = "SHAP Value",
    color = "Feature"
  ) +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))
# ------------------------
# DECISION BOUNDARY (PCA)
# ------------------------
pca <- prcomp(train.data[, -ncol(train.data)], center = TRUE, scale. = TRUE)
train_pca <- data.frame(pca$x[, 1:2])
train_pca$class <- train.data$class
test_pca <- data.frame(predict(pca, test.data)[, 1:2])
test_pca$class <- test.data$class

model_pca <- rpart(class ~ ., data = train_pca, method = "class", control = rpart.control(cp = 0))

x_min <- min(train_pca$PC1) - 1
x_max <- max(train_pca$PC1) + 1
y_min <- min(train_pca$PC2) - 1
y_max <- max(train_pca$PC2) + 1

grid <- expand.grid(
  PC1 = seq(x_min, x_max, length.out = 200),
  PC2 = seq(y_min, y_max, length.out = 200)
)
grid$pred <- predict(model_pca, grid, type = "class")

# Plot decision boundary
ggplot() +
  geom_tile(data = grid, aes(x = PC1, y = PC2, fill = pred), alpha = 0.3) +
  geom_point(data = train_pca, aes(x = PC1, y = PC2, color = class), size = 1.5) +
  labs(title = "Decision Boundary (PCA Projection)") +
  theme_minimal()

# ------------------------
# K-NEAREST NEIGHBORS (KNN)
# ------------------------

library(class)
library(ggplot2)
library(caret)
library(gridExtra)
library(randomForest)
library(iml)

print(common_cols)
# ------------------------
# Feature Scaling / Normalization
# ------------------------
# Ensure columns match between train and test data 
common_cols <- intersect(colnames(train.data), colnames(test.data))

# Subset both train and test data to only include the common columns
train.data_scaled <- train.data[, common_cols]
test.data_scaled <- test.data[, common_cols]

# Save class variable before scaling
train_class <- train.data$class
test_class <- test.data$class

# Subset both train and test data to only include the common columns
train.data_no_target <- train.data[, common_cols]
test.data_no_target <- test.data[, common_cols]

# Ensure that the data is numeric for scaling
train.data_no_target <- train.data_no_target[, sapply(train.data_no_target, is.numeric)]
test.data_no_target <- test.data_no_target[, sapply(test.data_no_target, is.numeric)]
# Scale train data (excluding target variable)
train.data_scaled <- scale(train.data_no_target)

# Scale the test data using parameters from the training data 
test.data_scaled <- scale(test.data_no_target, 
                          center = attr(train.data_scaled, "scaled:center"), 
                          scale = attr(train.data_scaled, "scaled:scale"))
# Convert scaled data back to a data frame
train.data_scaled <- as.data.frame(train.data_scaled)
test.data_scaled <- as.data.frame(test.data_scaled)

# Add class variable back to train data
train.data_scaled$class <- train_class

# Add class variable back to test data 
test.data_scaled$class <- test_class

# ------------------------
# KNN Model with Cross-Validation
# ------------------------

# Set seed for reproducibility
set.seed(345)

# Set up cross-validation and grid for tuning
train_control <- trainControl(method = "cv", number = 10)  # 10-fold cross-validation
grid <- expand.grid(k = 1:20)  # Test values for k from 1 to 20

# Train the KNN model
knn_model <- train(class ~ ., data = train.data_scaled, method = "knn",
                   trControl = train_control, tuneGrid = grid)

# Print the model to check results
print(knn_model)
# ------------------------
# Best K Selection
# ------------------------
best_k <- knn_model$bestTune$k
cat("Best k (from CV):", best_k, "\n")
# ------------------------
# KNN Model Evaluation
# ------------------------
# Ensure both train and test data have the same number of features
cat("Train data dimensions:", dim(train.data_scaled), "\n")
cat("Test data dimensions:", dim(test.data_scaled), "\n")
# Check if 'class' exists in test.data
if ("class" %in% colnames(test.data)) {
  cat("Class column found in test.data.\n")
} else {
  cat("Class column not found in test.data. Please ensure it is correctly added.\n")
}
cat("Train features columns:", colnames(train_features), "\n")
cat("Test data columns:", colnames(test.data_scaled), "\n")

colnames(train.data_scaled)
colnames(test.data_scaled)

# Ensure 'class' column exists in test data and add it if necessary
# If it exists, make sure it matches the levels of train.data$class
test.data$class <- factor(test.data$class, levels = levels(train.data$class))

# Ensure columns in train and test are identical
common_cols <- intersect(colnames(train.data_scaled), colnames(test.data_scaled))

# Subset both to ensure they have the same columns
train.data_scaled <- train.data_scaled[, common_cols]
test.data_scaled <- test.data_scaled[, common_cols]

# Check the column names for train and test data
cat("Train features columns:", colnames(train_features), "\n")
cat("Test data columns:", colnames(test.data_scaled), "\n")

# Align the columns between train and test data
common_columns <- intersect(colnames(train_features), colnames(test.data_scaled))

# Subset both datasets to contain only the common columns
train_features_aligned <- train_features[, common_columns]
test_data_aligned <- test.data_scaled[, common_columns]

# Check the dimensions again
cat("Aligned train data dimensions:", dim(train_features_aligned), "\n")
cat("Aligned test data dimensions:", dim(test_data_aligned), "\n")

# Perform prediction on test data using KNN
knn_pred_final <- knn(train = train_features_aligned, 
                      test = test_data_aligned, 
                      cl = train.data$class, 
                      k = best_k)


# Convert predicted values and actual values to factors (if not already)
knn_pred_final <- factor(knn_pred_final, levels = levels(train.data$class))
test.data$class <- factor(test.data$class, levels = levels(train.data$class))

# Accuracy
knn_accuracy <- mean(knn_pred_final == test.data$class)
cat("KNN Accuracy:", round(knn_accuracy * 100, 2), "%\n")

# Extract accuracy for each K from cross-validation results
knn_results <- knn_model$results
ggplot(knn_results, aes(x = k, y = Accuracy)) +
  geom_line(color = "blue") +
  geom_point(size = 2, color = "red") +
  geom_vline(xintercept = best_k, linetype = "dashed", color = "black") +
  labs(title = "KNN Accuracy vs. K",
       x = "Number of Neighbors (K)",
       y = "Cross-Validation Accuracy") +
  theme_minimal()

# Confusion Matrix
knn_cm <- confusionMatrix(knn_pred_final, test.data$class)
print(knn_cm)

# Convert confusion matrix to a format suitable for ggplot
cm_table <- as.data.frame(knn_cm$table)
colnames(cm_table) <- c("Predicted", "Actual", "Freq")

ggplot(cm_table, aes(x = Predicted, y = Actual, fill = Freq)) +
  geom_tile() +
  geom_text(aes(label = Freq), color = "white", size = 5) +
  scale_fill_gradient(low = "white", high = "red") +
  labs(title = "Confusion Matrix Heatmap") +
  theme_minimal()
# ------------------------
# Ensemble Methods: Bagging with KNN
# ------------------------
knn_bagging <- randomForest(class ~ ., data = train.data, method = "knn")
print(knn_bagging)

# ------------------------
# Model Interpretation with SHAP
# ------------------------
# Calculate SHAP values
predictor <- Predictor$new(knn_model, data = train.data_scaled, y = train.data$class)
shapley <- Shapley$new(predictor, x.interest = test.data_scaled[1, ])

# Sort SHAP values by the absolute magnitude of phi (importance)
shapley_values_sorted <- shapley_values[order(abs(shapley_values$phi), decreasing = TRUE), ]

# Show the top 10 most important features based on their SHAP values
top_shapley_values <- shapley_values_sorted[1:10, ]
print(top_shapley_values)

# Plot the top 10 most important features based on SHAP values
ggplot(top_shapley_values, aes(x = reorder(feature, abs(phi)), y = phi)) +
  geom_bar(stat = "identity", fill = "skyblue") +
  coord_flip() +
  labs(title = "Top 10 SHAP Values", x = "Feature", y = "SHAP Value") +
  theme_minimal()
# Check the feature value and SHAP value for a specific feature (e.g., "air_time_mean")
specific_feature <- shapley_values[shapley_values$feature == "air_time_mean", ]
print(specific_feature)

# ------------------------
# Visualization of Decision Boundaries (PCA)
# ------------------------
# Select only numeric columns
train.data_scaled_numeric <- train.data_scaled[, sapply(train.data_scaled, is.numeric)]
# Perform PCA on the scaled data
pca <- prcomp(train.data_scaled_numeric, center = TRUE, scale. = TRUE)

# Project training and testing data onto the first two principal components
train_pca <- as.data.frame(pca$x[, 1:2])
train_pca$class <- train.data$class
test_pca <- as.data.frame(predict(pca, test.data_scaled)[, 1:2])
test_pca$class <- test.data$class

# Generate grid for visualization
grid <- expand.grid(
  PC1 = seq(min(train_pca$PC1) - 1, max(train_pca$PC1) + 1, length.out = 200),
  PC2 = seq(min(train_pca$PC2) - 1, max(train_pca$PC2) + 1, length.out = 200)
)

grid_pca <- as.data.frame(grid)

# Perform KNN classification on grid
pred <- knn(train_pca[, 1:2], grid_pca[, 1:2], cl = train_pca$class, k = best_k)
grid_pca$pred <- pred

# Plot decision boundary
plot_knn <- ggplot(grid_pca, aes(x = PC1, y = PC2, fill = pred)) +
  geom_tile(alpha = 0.5) +
  geom_point(data = train_pca, aes(x = PC1, y = PC2, color = class), size = 1, inherit.aes = FALSE) + 
  scale_fill_manual(values = c("white", "yellow")) +  
  scale_color_manual(values = c("green", "red")) +  
  theme_minimal()
print(plot_knn)

