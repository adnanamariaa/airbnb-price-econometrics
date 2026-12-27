# 0. SETUP

library(dplyr)
library(caret)
library(glmnet)

# 1. LOAD TRAINING AND TEST DATA

id_types <- c(id = "character", host_id = "character")

train <- read.csv("data/processed/train.csv", colClasses = id_types)

test <- read.csv("data/processed/test.csv", colClasses = id_types)

# 2. DATA VALIDATION

dim(train)
dim(test)

names(train)

str(train)

sum(is.na(train))
sum(is.na(test))

length(intersect(train$id, test$id))

install.packages(c("dplyr", "caret", "glmnet"))

# 3. DATA PREPARATION FOR MACHINE LEARNING

# Encode district as a categorical variable with consistent levels

train$district <- factor(train$district)

test$district <- factor(
  test$district,
  levels = levels(train$district)
)

class(train$district)

levels(train$district)

nlevels(train$district)

sum(is.na(test$district))

# Create a common model formula and exclude non-predictor columns

ml_formula <- log_price ~ . - price - id - host_id - quote_nights

# Convert predictors into numeric matrices

x_train <- model.matrix(ml_formula, data = train)[, -1]

x_test <- model.matrix(ml_formula, data = test)[, -1]

dim(x_train)

dim(x_test)

colnames(x_train)

identical(colnames(x_train), colnames(x_test))

# Extract the target variable
length(y_train)
length(y_test)

head(y_train)

nrow(x_train) == length(y_train)
nrow(x_test) == length(y_test)

# 4. BASELINE MODEL

# Calculate the mean nightly price in the training set

baseline_mean <- mean(train$price)

baseline_mean

# Predict the training mean for every test observation

baseline_pred <- rep(baseline_mean, nrow(test))

length(baseline_pred)

head(baseline_pred)

# Define a common evaluation function for all models

evaluate_model <- function(actual, predicted) {
  data.frame(
    RMSE = caret::RMSE(predicted, actual),
    MAE = caret::MAE(predicted, actual),
    MAPE = mean(abs((actual - predicted) / actual)) * 100,
    R2 = 1 - sum((actual - predicted)^2) /
      sum((actual - mean(actual))^2)
  )
}

# Evaluate the baseline model on the test set

baseline_metrics <- evaluate_model(
  actual = test$price,
  predicted = baseline_pred
)

baseline_metrics

length(intersect(train$id, test$id))

length(intersect(train$host_id, test$host_id))

# 5. CROSS-VALIDATION SETUP

# Create reproducible and consistent folds for all ML models

set.seed(123)

fold_id <- caret::createFolds(
  y_train,
  k = 5,
  list = FALSE
)

length(fold_id)

head(fold_id)

table(fold_id)