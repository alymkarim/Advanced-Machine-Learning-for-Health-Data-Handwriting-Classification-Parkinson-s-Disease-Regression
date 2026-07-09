install.packages('car')
library(car)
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

lines <- readLines("parkinsons_updrs.data", n = 5)
print(lines)

# Load Data
parkinson_tele <- read.csv("parkinsons_updrs.data", header = FALSE)

# Assign column names
colnames(parkinson_tele) <- c("subject", "age", "sex", "test_time", "motor_UPDRS", "total_UPDRS",
                    "Jitter%", "Jitter(Abs)", "Jitter:RAP", "Jitter:PPQ5", "Jitter:DDP",
                    "Shimmer", "Shimmer(dB)", "Shimmer:APQ3", "Shimmer:APQ5",
                    "Shimmer:APQ11", "Shimmer:DDA", "NHR", "HNR", "RPDE", "DFA", "PPE")
parkinson_tele <- parkinson_tele[-1, ]

# Convert categorical variables
parkinson_tele$sex <- as.factor(parkinson_tele$sex)

#Make Column Names R-Compatible
colnames(parkinson_tele) <- make.names(colnames(parkinson_tele))
colnames(parkinson_tele)

parkinson_tele$motor_UPDRS <- as.numeric(parkinson_tele$motor_UPDRS)

#Convert Columns to Numeric
parkinson_tele$age <- as.numeric(parkinson_tele$age)
parkinson_tele$test_time <- as.numeric(parkinson_tele$test_time)
parkinson_tele$Jitter. <- as.numeric(parkinson_tele$Jitter.)
parkinson_tele$Shimmer <- as.numeric(parkinson_tele$Shimmer)
parkinson_tele$HNR <- as.numeric(parkinson_tele$HNR)
parkinson_tele$RPDE <- as.numeric(parkinson_tele$RPDE)
parkinson_tele$DFA <- as.numeric(parkinson_tele$DFA)
parkinson_tele$PPE <- as.numeric(parkinson_tele$PPE)
parkinson_tele$sex <- as.numeric(as.character(parkinson_tele$sex))
parkinson_tele <- na.omit(parkinson_tele)

#Check Correlations Between Variables
cor_matrix <- cor(parkinson_tele[, c("age", "sex", "test_time", "Jitter.", "Shimmer", "HNR", "RPDE", "DFA", "PPE")], use = "complete.obs")
print(cor_matrix)

# Train-test split (80% train, 20% test)
set.seed(123)
train_index_regression <- createDataPartition(parkinson_tele$motor_UPDRS, p = 0.8, list = FALSE)
train_data_regression <- parkinson_tele[train_index_regression, ]
test_data_regression <- parkinson_tele[-train_index_regression, ]

#Fit a Simple Linear Model
lm_model_simple <- lm(motor_UPDRS ~ age + sex + test_time, data = train_data_regression)
summary(lm_model_simple)

#Build a Multiple Linear Regression Model
mlr_model <- lm(motor_UPDRS ~ age + sex + test_time + Jitter. + Shimmer + HNR + RPDE + DFA + PPE, 
                data = train_data_regression)
summary(mlr_model)

# Check for Multicollinearity
vif_values <- vif(mlr_model)
print(vif_values)

# Remove variables with high VIF (>10) if needed 
# mlr_model <- update(mlr_model, . ~ . - variable_with_high_vif)

#Stepwise Model Selection
step_model <- step(mlr_model, direction = "both")
summary(step_model)
library(glmnet)
# LASSO Feature Selection
x <- model.matrix(motor_UPDRS ~ ., data = train_data_regression)[,-1]
y <- train_data_regression$motor_UPDRS
lasso_model <- cv.glmnet(x, y, alpha = 1)
print(coef(lasso_model, s = "lambda.min"))

# Model Evaluation on Test Set
predictions <- predict(mlr_model, newdata = test_data_regression)

# Compute Performance Metrics
mse <- mean((test_data_regression$motor_UPDRS - predictions)^2)
rmse <- sqrt(mse)
rsq <- cor(test_data_regression$motor_UPDRS, predictions)^2
adj_rsq <- summary(mlr_model)$adj.r.squared

# Print Performance Metrics
cat("MSE:", mse, "\n")
cat("RMSE:", rmse, "\n")
cat("R-squared:", rsq, "\n")
cat("Adjusted R-squared:", adj_rsq, "\n")

#Model Evaluation
par(mfrow = c(2, 2))
plot(mlr_model)

# Plot the residuals of the model
residuals_test <- test_data_regression$motor_UPDRS - predictions
plot(predictions, residuals_test, 
     main = "Residuals vs Fitted", 
     xlab = "Fitted Values", 
     ylab = "Residuals")
abline(h = 0, col = "red", lty = 2)  # Horizontal line at zero

# Adding interaction terms between variables
mlr_model_interaction <- lm(motor_UPDRS ~ age * sex + test_time + Jitter. + Shimmer + HNR + RPDE + DFA + PPE, data = test_data_regression)
summary(mlr_model_interaction)

#Predicted vs Actual Comparison
plot(test_data_regression$motor_UPDRS, predictions, 
     xlab = "Actual motor_UPDRS", ylab = "Predicted motor_UPDRS",
     main = "Actual vs Predicted motor_UPDRS")
abline(0,1, col = "red")  # Perfect fit line

