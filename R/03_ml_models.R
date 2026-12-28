# 0. SETUP

required_packages <- c(
  "dplyr", "caret", "glmnet", "ggplot2"
)

missing_packages <- required_packages[
  !required_packages %in% rownames(installed.packages())
]

if (length(missing_packages) > 0) {
  install.packages(missing_packages)
}

library(dplyr)
library(caret)
library(glmnet)
library(ggplot2)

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

y_train <- train$log_price
y_test <- test$log_price

length(y_train)
length(y_test)

head(y_train)

nrow(x_train) == length(y_train)
nrow(x_test) == length(y_test)

# Validate model inputs

stopifnot(
  identical(colnames(x_train), colnames(x_test)),
  nrow(x_train) == length(y_train),
  nrow(x_test) == length(y_test),
  length(intersect(train$id, test$id)) == 0,
  all(is.finite(x_train)),
  all(is.finite(x_test)),
  all(test$price > 0)
)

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

# 6. RIDGE REGRESSION

# Train Ridge using the same 5-fold cross-validation setup

set.seed(123)

ridge_cv <- cv.glmnet(
  x = x_train,
  y = y_train,
  alpha = 0,
  foldid = fold_id,
  standardize = TRUE,
  type.measure = "mse"
)

# Extract the optimal regularization parameters

ridge_cv$lambda.min

ridge_cv$lambda.1se

# Visualize cross-validation results

plot(ridge_cv)

# Extend the lambda grid to explore weaker regularization

ridge_lambda_grid <- c(
  ridge_cv$lambda,
  min(ridge_cv$lambda) * 10^seq(-0.05, -2, length.out = 40)
)

set.seed(123)

ridge_cv <- cv.glmnet(
  x = x_train,
  y = y_train,
  alpha = 0,
  foldid = fold_id,
  lambda = ridge_lambda_grid,
  standardize = TRUE,
  type.measure = "mse"
)

ridge_cv$lambda.min
ridge_cv$lambda.1se

min(ridge_cv$cvm)

plot(ridge_cv)

# Generate predictions on the test set

ridge_pred_log <- predict(
  ridge_cv,
  newx = x_test,
  s = "lambda.min"
)

# Convert predicted log prices back to euros

ridge_pred <- as.numeric(exp(ridge_pred_log))

# Evaluate Ridge predictions in euros

ridge_metrics <- evaluate_model(
  actual = test$price,
  predicted = ridge_pred
)

ridge_metrics

head(data.frame(
  Actual = test$price,
  Predicted = ridge_pred
))

# 7. LASSO REGRESSION

# Train Lasso using the same cross-validation folds

set.seed(123)

lasso_cv <- cv.glmnet(
  x = x_train,
  y = y_train,
  alpha = 1,
  foldid = fold_id,
  standardize = TRUE,
  type.measure = "mse"
)

# Extract the optimal regularization parameters

lasso_cv$lambda.min
lasso_cv$lambda.1se

min(lasso_cv$cvm)

plot(lasso_cv)

# Extract Lasso coefficients at the optimal lambda

lasso_coef <- as.matrix(
  coef(lasso_cv, s = "lambda.min")
)

lasso_coef

# Identify predictors with zero coefficients

lasso_removed <- rownames(lasso_coef)[lasso_coef[, 1] == 0]

lasso_removed

# Count non-zero coefficients excluding the intercept

sum(lasso_coef[-1, 1] != 0)

# Generate predictions on the test set

lasso_pred_log <- predict(
  lasso_cv,
  newx = x_test,
  s = "lambda.min"
)

# Convert predicted log prices back to euros

lasso_pred <- as.numeric(exp(lasso_pred_log))

# Evaluate Lasso predictions

lasso_metrics <- evaluate_model(
  actual = test$price,
  predicted = lasso_pred
)

lasso_metrics

# Compare actual and predicted prices

head(data.frame(
  Actual = test$price,
  Predicted = lasso_pred
))

# 8. ELASTIC NET REGRESSION

# Define candidate alpha values

alpha_grid <- seq(0.1, 0.9, by = 0.1)

alpha_grid

# Initialize storage for Elastic Net models

elastic_models <- vector("list", length(alpha_grid))

elastic_results <- data.frame(
  Alpha = alpha_grid,
  Lambda = NA_real_,
  CV_MSE = NA_real_
)

# Optimize lambda for each candidate alpha

for (i in seq_along(alpha_grid)) {
  
  set.seed(123)
  
  elastic_models[[i]] <- cv.glmnet(
    x = x_train,
    y = y_train,
    alpha = alpha_grid[i],
    foldid = fold_id,
    standardize = TRUE,
    type.measure = "mse"
  )
  
  elastic_results$Lambda[i] <- elastic_models[[i]]$lambda.min
  
  elastic_results$CV_MSE[i] <- min(elastic_models[[i]]$cvm)
}

elastic_results

# Select the best Elastic Net model based on CV MSE

best_index <- which.min(elastic_results$CV_MSE)

best_alpha <- elastic_results$Alpha[best_index]

elastic_cv <- elastic_models[[best_index]]

best_alpha

elastic_cv$lambda.min
elastic_cv$lambda.1se

plot(elastic_cv)

# Extract Elastic Net coefficients

elastic_coef <- as.matrix(
  coef(elastic_cv, s = "lambda.min")
)

elastic_coef

# Identify predictors with zero coefficients

elastic_removed <- rownames(elastic_coef)[elastic_coef[, 1] == 0]

elastic_removed

sum(elastic_coef[-1, 1] != 0)

# Generate predictions on the test set

elastic_pred_log <- predict(
  elastic_cv,
  newx = x_test,
  s = "lambda.min"
)

# Convert predicted log prices back to euros

elastic_pred <- as.numeric(exp(elastic_pred_log))

# Evaluate Elastic Net predictions

elastic_metrics <- evaluate_model(
  actual = test$price,
  predicted = elastic_pred
)

elastic_metrics

head(data.frame(
  Actual = test$price,
  Predicted = elastic_pred
))

# 9. MODEL COMPARISON

# Combine the evaluation metrics of all models

model_comparison <- data.frame(
  Model = c("Baseline", "Ridge", "Lasso", "Elastic Net"),
  rbind(
    baseline_metrics,
    ridge_metrics,
    lasso_metrics,
    elastic_metrics
  )
)

model_comparison

# Compare regularization parameters and active predictors

regularization_comparison <- data.frame(
  Model = c("Ridge", "Lasso", "Elastic Net"),
  Alpha = c(0, 1, best_alpha),
  Lambda = c(
    ridge_cv$lambda.min,
    lasso_cv$lambda.min,
    elastic_cv$lambda.min
  ),
  CV_MSE = c(
    min(ridge_cv$cvm),
    min(lasso_cv$cvm),
    min(elastic_cv$cvm)
  ),
  Active_Predictors = c(
    sum(as.matrix(coef(ridge_cv, s = "lambda.min"))[-1, 1] != 0),
    sum(lasso_coef[-1, 1] != 0),
    sum(elastic_coef[-1, 1] != 0)
  )
)

regularization_comparison

# 10. RESULTS VISUALIZATION

# Prepare error metrics for visualization

error_plot_data <- data.frame(
  Model = rep(model_comparison$Model, 2),
  Metric = rep(c("RMSE", "MAE"), each = nrow(model_comparison)),
  Error = c(model_comparison$RMSE, model_comparison$MAE)
)

error_plot_data

# Compare RMSE and MAE across models

ggplot(error_plot_data, aes(x = Model, y = Error, fill = Metric)) +
  geom_col(position = "dodge") +
  geom_text(
    aes(label = round(Error, 2)),
    position = position_dodge(width = 0.9),
    vjust = -0.5,
    size = 3.5
  ) +
  scale_fill_manual(values = c("RMSE" = "#2563EB", "MAE" = "#0D9488")) +
  labs(
    title = "Predictive Performance by Model",
    subtitle = "Evaluation on the test set",
    x = "Model",
    y = "Prediction error (EUR)",
    fill = "Metric"
  ) +
  scale_y_continuous(expand = expansion(mult = c(0, 0.15))) +
  theme_minimal()

# Prepare actual and predicted prices for visualization

prediction_plot_data <- data.frame(
  Model = rep(
    c("Baseline", "Ridge", "Lasso", "Elastic Net"),
    each = nrow(test)
  ),
  Actual = rep(test$price, 4),
  Predicted = c(
    baseline_pred,
    ridge_pred,
    lasso_pred,
    elastic_pred
  )
)

prediction_plot_data$Model <- factor(
  prediction_plot_data$Model,
  levels = c("Baseline", "Ridge", "Lasso", "Elastic Net")
)

# Compare actual and predicted prices

price_limits <- c(
  0,
  max(prediction_plot_data$Actual, prediction_plot_data$Predicted)
)

ggplot(prediction_plot_data, aes(x = Actual, y = Predicted)) +
  geom_abline(
    intercept = 0,
    slope = 1,
    color = "#DC2626",
    linetype = "dashed"
  ) +
  geom_point(
    color = "#2563EB",
    alpha = 0.35,
    size = 1
  ) +
  facet_wrap(~ Model, ncol = 2) +
  coord_equal(xlim = price_limits, ylim = price_limits) +
  labs(
    title = "Actual vs. Predicted Airbnb Prices",
    subtitle = "Test set predictions by model",
    x = "Actual price (EUR)",
    y = "Predicted price (EUR)"
  ) +
  theme_minimal()

# Calculate prediction errors for each model

prediction_plot_data$Error <-
  prediction_plot_data$Actual - prediction_plot_data$Predicted

# Calculate mean signed prediction errors

mean_errors <- aggregate(
  Error ~ Model,
  data = prediction_plot_data,
  FUN = mean
)

mean_errors

# Compare the distribution of prediction errors

ggplot(prediction_plot_data, aes(x = Model, y = Error, fill = Model)) +
  geom_boxplot(outlier.alpha = 0.3) +
  geom_hline(
    yintercept = 0,
    color = "#DC2626",
    linetype = "dashed"
  ) +
  labs(
    title = "Distribution of Prediction Errors",
    subtitle = "Positive errors indicate underprediction",
    x = "Model",
    y = "Prediction error (EUR)"
  ) +
  theme_minimal() +
  theme(legend.position = "none")

# Extract Ridge coefficients

ridge_coef <- as.matrix(
  coef(ridge_cv, s = "lambda.min")
)

ridge_coef

# Combine coefficients from regularized models

coefficient_comparison <- data.frame(
  Predictor = rownames(ridge_coef),
  Ridge = ridge_coef[, 1],
  Lasso = lasso_coef[, 1],
  Elastic_Net = elastic_coef[, 1]
)

coefficient_comparison

# Select relevant predictors for visualization

selected_predictors <- c(
  "accommodates",
  "bedrooms",
  "bathrooms",
  "shared_bath",
  "private_room",
  "superhost",
  "dist_center",
  "districtInnere Stadt",
  "districtLiesing"
)

selected_coefs <- coefficient_comparison[
  match(selected_predictors, coefficient_comparison$Predictor),
]

# Reshape coefficients for visualization

coefficient_plot_data <- data.frame(
  Predictor = rep(selected_coefs$Predictor, 3),
  Model = rep(
    c("Ridge", "Lasso", "Elastic Net"),
    each = nrow(selected_coefs)
  ),
  Coefficient = c(
    selected_coefs$Ridge,
    selected_coefs$Lasso,
    selected_coefs$Elastic_Net
  )
)

# Visualize coefficient estimates across models

ggplot(
  coefficient_plot_data,
  aes(x = Predictor, y = Coefficient, fill = Model)
) +
  geom_col(position = "dodge") +
  geom_hline(
    yintercept = 0,
    color = "black",
    linetype = "dashed"
  ) +
  coord_flip() +
  scale_fill_manual(values = c(
    "Ridge" = "#2563EB",
    "Lasso" = "#0D9488",
    "Elastic Net" = "#EA580C"
  )) +
  labs(
    title = "Coefficient Comparison",
    subtitle = "Selected predictors across regularized models",
    x = "Predictor",
    y = "Estimated coefficient",
    fill = "Model"
  ) +
  theme_minimal()

# 11. COMPARISON WITH THE ECONOMETRIC MODEL

# Prepare separate datasets for the econometric model

econ_train <- train
econ_test <- test

econ_train$district <- relevel(
  factor(econ_train$district),
  ref = "Innere Stadt"
)

econ_test$district <- factor(
  econ_test$district,
  levels = levels(econ_train$district)
)

# Reproduce the final econometric model from Part B

econ_model <- lm(
  log_price ~ log(accommodates) + bedrooms + bathrooms +
    n_amenities + host_years + rating + rating_clean +
    log(n_reviews) + log(dist_center) + rating_location +
    shared_bath + private_room + superhost + multi_host +
    district,
  data = econ_train
)

summary(econ_model)

# Generate econometric predictions on the test set

econ_pred_log <- predict(
  econ_model,
  newdata = econ_test
)

length(econ_pred_log)

head(econ_pred_log)

# Calculate Duan's smearing factor using training residuals

econ_smearing <- mean(
  exp(residuals(econ_model))
)

econ_smearing

# Convert predicted log prices back to euros

econ_pred <- as.numeric(
  exp(econ_pred_log) * econ_smearing
)

# Evaluate econometric predictions

econ_metrics <- evaluate_model(
  actual = test$price,
  predicted = econ_pred
)

econ_metrics

head(data.frame(
  Actual = test$price,
  Predicted = econ_pred
))

# Apply Duan's smearing correction to regularized models

calculate_smearing <- function(model, x_train, y_train) {
  
  train_predictions <- as.numeric(
    predict(model, newx = x_train, s = "lambda.min")
  )
  
  train_residuals <- y_train - train_predictions
  
  mean(exp(train_residuals))
}

ridge_smearing <- calculate_smearing(
  ridge_cv, x_train, y_train
)

lasso_smearing <- calculate_smearing(
  lasso_cv, x_train, y_train
)

elastic_smearing <- calculate_smearing(
  elastic_cv, x_train, y_train
)

smearing_comparison <- data.frame(
  Model = c("Econometric", "Ridge", "Lasso", "Elastic Net"),
  Smearing_Factor = c(
    econ_smearing,
    ridge_smearing,
    lasso_smearing,
    elastic_smearing
  )
)

smearing_comparison

# Apply smearing factors to test predictions

ridge_pred_corrected <- ridge_pred * ridge_smearing

lasso_pred_corrected <- lasso_pred * lasso_smearing

elastic_pred_corrected <- elastic_pred * elastic_smearing

ridge_metrics_corrected <- evaluate_model(
  actual = test$price,
  predicted = ridge_pred_corrected
)

lasso_metrics_corrected <- evaluate_model(
  actual = test$price,
  predicted = lasso_pred_corrected
)

elastic_metrics_corrected <- evaluate_model(
  actual = test$price,
  predicted = elastic_pred_corrected
)

ridge_metrics_corrected
lasso_metrics_corrected
elastic_metrics_corrected

# Final comparison of econometric and machine learning models

final_comparison <- data.frame(
  Model = c(
    "Baseline",
    "Econometric",
    "Ridge",
    "Lasso",
    "Elastic Net"
  ),
  rbind(
    baseline_metrics,
    econ_metrics,
    ridge_metrics_corrected,
    lasso_metrics_corrected,
    elastic_metrics_corrected
  )
)

final_comparison

final_comparison_rounded <- final_comparison

final_comparison_rounded[, -1] <- round(
  final_comparison_rounded[, -1], 4
)

print(final_comparison_rounded)

# Prepare final performance data for visualization

final_error_plot_data <- data.frame(
  Model = rep(final_comparison$Model, 2),
  Metric = rep(
    c("RMSE", "MAE"),
    each = nrow(final_comparison)
  ),
  Error = c(
    final_comparison$RMSE,
    final_comparison$MAE
  )
)

final_error_plot_data$Model <- factor(
  final_error_plot_data$Model,
  levels = final_comparison$Model
)

# Visualize final predictive performance

final_error_plot <- ggplot(
  final_error_plot_data,
  aes(x = Model, y = Error, fill = Metric)
) +
  geom_col(position = "dodge") +
  geom_text(
    aes(label = round(Error, 2)),
    position = position_dodge(width = 0.9),
    vjust = -0.5,
    size = 3.5
  ) +
  scale_fill_manual(
    values = c("RMSE" = "#2563EB", "MAE" = "#0D9488")
  ) +
  labs(
    title = "Econometric vs. Machine Learning Models",
    subtitle = "Predictive performance on the test set",
    x = "Model",
    y = "Prediction error (EUR)",
    fill = "Metric"
  ) +
  scale_y_continuous(
    expand = expansion(mult = c(0, 0.15))
  ) +
  theme_minimal()

print(final_error_plot)

# 12. EXPORT RESULTS

dir.create(
  "outputs/ml",
  recursive = TRUE,
  showWarnings = FALSE
)

# Export comparison tables

write.csv(
  final_comparison,
  "outputs/ml/final_comparison.csv",
  row.names = FALSE
)

write.csv(
  regularization_comparison,
  "outputs/ml/regularization_comparison.csv",
  row.names = FALSE
)

write.csv(
  smearing_comparison,
  "outputs/ml/smearing_comparison.csv",
  row.names = FALSE
)

# Export actual and predicted prices

final_predictions <- data.frame(
  id = test$id,
  Actual = test$price,
  Baseline = baseline_pred,
  Econometric = econ_pred,
  Ridge = ridge_pred_corrected,
  Lasso = lasso_pred_corrected,
  Elastic_Net = elastic_pred_corrected
)

write.csv(
  final_predictions,
  "outputs/ml/final_predictions.csv",
  row.names = FALSE
)

# Export final performance plot

ggsave(
  filename = "outputs/ml/final_comparison.png",
  plot = final_error_plot,
  width = 10,
  height = 6,
  dpi = 300,
  bg = "white"
)

list.files("outputs/ml")

# 13. INTERPRETATION AND CONCLUSIONS

# 13.1. Predictive performance

# All three regularized models substantially outperform
# the naive baseline.

# After applying Duan's smearing correction, the econometric
# model achieves the lowest RMSE (74.60 EUR), MAE (42.82 EUR)
# and MAPE (28.36%), with a test R-squared of 0.4093.

# Ridge, Lasso and Elastic Net achieve very similar
# predictive performance, with minor differences between them.


# 13.2. Regularization and variable selection

# Ridge retains all 36 predictors, while Lasso and Elastic Net
# retain 35 predictors at lambda.min.

# Both Lasso and Elastic Net shrink the coefficient of
# districtLiesing to zero, relative to the reference district.

# The selected small regularization parameters suggest
# that strong regularization is not necessary for these models.


# 13.3. Economic interpretation

# The regularized and econometric models show consistent
# coefficient signs for several important predictors.

# Bedrooms, bathrooms, amenities and Superhost status
# are positively associated with nightly prices.

# Shared bathrooms, private rooms and distance from
# the city centre are negatively associated with prices.

# These associations should not be interpreted as causal effects.


# 13.4. Explanatory versus predictive modelling

# Classical econometric models emphasize economic interpretation
# and statistical inference.

# Regularized regression emphasizes predictive performance,
# coefficient shrinkage and variable selection.

# In this study, regularization does not outperform
# the selected econometric model on the test set.


# 13.5. Limitations

# The econometric model includes logarithmic transformations
# of three predictors, unlike the regularized models.

# Therefore, performance differences cannot be attributed
# exclusively to regularization.

# The training and test datasets share some hosts,
# limiting conclusions about generalization to unseen hosts.

# The cross-sectional dataset does not capture seasonal changes
# or all factors that may influence Airbnb prices.