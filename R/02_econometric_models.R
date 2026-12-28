# =============================================================================
#  Part B - Classical econometric modelling
#  Data: Inside Airbnb, Vienna, snapshot of 17 Sep 2026
# =============================================================================


# -----------------------------------------------------------------------------
# 0. SETUP
# -----------------------------------------------------------------------------
# Install only the packages that are missing from the current R environment.
# This prevents unnecessary installations every time the script is executed.

install_if_missing <- function(packages) {
  
  # Get the names of all installed packages
  installed <- rownames(installed.packages())
  
  # Identify the packages that are not installed yet
  missing_packages <- packages[!(packages %in% installed)]
  
  # Install missing packages only if there are any
  if (length(missing_packages) > 0) {
    install.packages(missing_packages)
  }
}

# Define the packages required for the econometric analysis
required_packages <- c(
  "dplyr", "ggplot2", "stargazer", "lmtest",
  "sandwich", "car", "tseries", "caret"
)

# Check and install missing packages
install_if_missing(required_packages)

# Load the required packages into the current R session
library(dplyr)     # Data manipulation
library(ggplot2)   # Data visualization and diagnostic plots
library(stargazer) # Regression tables and model comparison
library(lmtest)    # Econometric diagnostic tests
library(sandwich)  # Robust and clustered standard errors
library(car)       # Multicollinearity and hypothesis testing
library(tseries)   # Jarque-Bera normality test
library(caret)     # Prediction accuracy and cross-validation

# Confirm that the setup is complete
message("Setup complete. All eight packages are loaded.")

# Reduce scientific notation to improve numerical readability
options(scipen = 999)

# -----------------------------------------------------------------------------
# 1. LOAD AND CHECK THE PROCESSED DATA
# -----------------------------------------------------------------------------

# Load the training and testing datasets prepared in Part A.
# Read id and host_id as character strings to prevent precision loss
# when importing large numerical identifiers.

train <- read.csv("data/processed/train.csv",
                  colClasses = c(id = "character", host_id = "character"))

test <- read.csv("data/processed/test.csv",
                 colClasses = c(id = "character", host_id = "character"))

# Check whether both identifiers are stored as character strings
# in the training dataset.

if (class(train$id) == "character" & class(train$host_id) == "character") {
  print("Both id and host_id are stored as character strings")
} else {
  print("At least one identifier is not stored as a character string")
}
if (class(test$id) == "character" & class(test$host_id) == "character") {
  print("Both id and host_id are stored as character strings")
} else {
  print("At least one identifier is not stored as a character string")
}

# Check the dimensions of both datasets (rows and columns)
dim(train) # 5908 observations and 20 variables
dim(test)  # 1475 observations and 20 variables

# Display the column names of both datasets
names(train)
names(test)

# Inspect the structure and data types of each variable
str(train)
str(test)

# Check for missing values in both datasets
# The expected result is 0 for each dataset.

sum(is.na(train))
sum(is.na(test))


# 1.1. DEPENDENT VARIABLE ANALYSIS

# Compare descriptive statistics of the original and log-transformed prices.
# The summary includes the minimum, quartiles, median, mean and maximum.

summary(train$price)
summary(train$log_price)


# Visualize the distribution of nightly prices in euros

hist(train$price,
     main = "Distribution of nightly prices",
     xlab = "Price (EUR)",
     ylab = "Frequency",
     col = "lightblue")

# Visualize the distribution of log-transformed nightly prices
# to assess whether the logarithmic transformation reduces skewness.

hist(train$log_price,
     main = "Distribution of log-transformed nightly prices",
     xlab = "Log price",
     ylab = "Frequency",
     col = "lightblue")

# -----------------------------------------------------------------------------
# 2. SPECIFICATION AND ESTIMATION OF THE MULTIPLE REGRESSION MODEL
# -----------------------------------------------------------------------------

# 2.1. Economic hypotheses and expected coefficient signs

# Research question:
# To what extent do property characteristics, host reputation and location
# explain differences in nightly Airbnb prices in Vienna?

# Dependent variable:
# log_price - Natural logarithm of the nightly price in euros.
# The logarithmic transformation may reduce positive skewness and allows
# regression coefficients to be interpreted in percentage terms.

# Expected coefficient signs are based on economic reasoning,
# holding all other explanatory variables constant (ceteris paribus).

# Property characteristics
# accommodates (+): Higher accommodation capacity may justify higher nightly prices.
# bedrooms (+): Additional bedrooms provide more space and privacy.
# bathrooms (+): Additional bathrooms increase comfort and convenience.
# shared_bath (-): Shared bathrooms reduce privacy and may lower nightly prices.
# n_amenities (+): More amenities increase the attractiveness of a property.
# private_room (-): Private rooms generally offer less privacy and space
# than entire homes or apartments.

# Host characteristics and reputation
# superhost (+): Superhost status signals reliability and service quality.
# host_years (+): More experienced hosts may provide better services
# and develop more effective pricing strategies.
# rating (+): Higher overall ratings may increase guests' willingness to pay.
# rating_clean (+): Higher cleanliness ratings may justify higher prices.
# n_reviews (uncertain): More reviews may indicate greater popularity,
# but lower prices may also attract more guests and generate more reviews.
# multi_host (uncertain): Professional hosts may charge higher prices
# due to better services or lower prices due to economies of scale.

# Location
# dist_center (-): Properties located further from the city centre
# may be less attractive to tourists and have lower nightly prices.
# rating_location (+): Better location ratings may increase willingness to pay.
# district (category-specific): Price differences depend on the characteristics
# of each district relative to the selected reference district.


# 2.2. Baseline model specification

# The baseline model includes 10 quantitative explanatory variables
# related to property characteristics, host reputation and location.

# Binary indicators and district effects will be introduced in an
# extended specification to assess their additional explanatory power.

# The dependent variable is log_price, which allows the coefficients
# to be interpreted in terms of relative changes in nightly prices.

# 2.3. Model estimation using Ordinary Least Squares (OLS)

# Estimate the baseline multiple regression model using the training dataset.
# The coefficients are estimated using the Ordinary Least Squares method,
# which minimizes the sum of squared residuals.

model1 <- lm(log_price ~ accommodates + bedrooms + bathrooms + n_amenities +
               host_years + rating + rating_clean + n_reviews +
               dist_center + rating_location, data = train)

# Display the regression results, including coefficient estimates,
# standard errors, significance tests and goodness-of-fit measures.
summary(model1)

# 2.4. Economic interpretation of the estimated coefficients

# Convert the estimated coefficients into exact percentage changes.
# Exclude the intercept and round the results to two decimal places.
percentage_changes <- round((exp(coef(model1)[-1]) - 1) * 100, 2)

percentage_changes

# Economic interpretation of the estimated coefficients.
# All interpretations assume that the other explanatory variables
# remain constant (ceteris paribus).

# Property characteristics
# accommodates: One additional guest in accommodation capacity
# is associated with an 8.00% higher nightly price.
# bedrooms: One additional bedroom is associated with a 14.51% higher price.
# bathrooms: One additional bathroom is associated with a 4.71% higher price.
# n_amenities: One additional amenity is associated with a 0.46% higher price.

# Host characteristics and reputation
# host_years: One additional year of hosting experience is associated
# with a 1.43% higher nightly price.
# rating: A one-point increase in the overall rating is associated
# with a 4.36% higher price, although the coefficient is not statistically
# significant at the 5% level.
# rating_clean: A one-point increase in the cleanliness rating
# is associated with a 17.22% higher price.
# n_reviews: One additional review is associated with a 0.08% lower price.

# Location
# dist_center: Each additional kilometre from the city centre
# is associated with a 4.52% lower nightly price.
# rating_location: A one-point increase in the location rating
# is associated with a 6.37% higher price.

# The estimated coefficient signs are consistent with the initial
# directional hypotheses. The number of reviews has a negative coefficient,
# which may reflect higher booking volumes among more affordable properties.


# -----------------------------------------------------------------------------
# 3. PARAMETER TESTING AND MODEL VALIDITY
# -----------------------------------------------------------------------------

# 3.1. Individual significance of regression coefficients (t-test)

# Define the significance level for hypothesis testing.
alpha <- 0.05

# Extract the coefficient estimates, standard errors,
# t-statistics and p-values from the baseline regression model.
coefficients_table <- summary(model1)$coefficients

# Display the coefficient table.
coefficients_table

# Extract the p-values for individual significance testing.
p_values <- coefficients_table[, 4]

# Display the extracted p-values.
p_values

# Identify statistically significant coefficients at the 5% significance level.
significant_coefficients <- if_else(p_values < alpha, TRUE, FALSE)
significant_coefficients

# Identify coefficients that are not statistically significant at the 5% level.
insignificant_coefficients <- names(p_values)[!significant_coefficients]
insignificant_coefficients

# At the 5% significance level, 9 out of 10 explanatory variables
# are statistically significant in the baseline model.
# The overall rating is only significant at the 10% level (p = 0.0829).
# Its inclusion will be reassessed after further model diagnostics.

# 3.2. Confidence intervals for regression coefficients

# Calculate the confidence level based on the significance level.
confidence_level <- 1 - alpha

# Compute the 95% confidence intervals for all regression coefficients.
confidence_intervals <- confint(model1, level = confidence_level)

# Display the confidence intervals rounded to five decimal places.
round(confidence_intervals, digits = 5)

# The 95% confidence intervals confirm the results of the individual t-tests.
# All explanatory variables except rating have confidence intervals
# that exclude zero, indicating statistical significance at the 5% level.

# The confidence interval for rating [-0.00557, 0.09098] includes zero.
# Therefore, we fail to reject the null hypothesis for this coefficient.

# Positive confidence intervals indicate positive associations,
# while entirely negative intervals indicate negative associations
# with the logarithm of nightly prices, holding other variables constant.


# 3.3. Overall significance of the regression model (F-test)

# Extract the F-statistic and its associated degrees of freedom.
f_statistic <- summary(model1)$fstatistic

# Display the F-statistic and degrees of freedom.
f_statistic

# Extract the F-statistic value.
f_value <- f_statistic[1]

# Extract the numerator degrees of freedom.
df1 <- f_statistic[2]

# Extract the denominator degrees of freedom.
df2 <- f_statistic[3]

# Calculate the p-value associated with the overall F-test.
f_p_value <- pf(f_value, df1, df2, lower.tail = FALSE)

# Display the p-value.
f_p_value

# Check whether the regression model is statistically significant
# at the 5% significance level.
if (f_p_value < alpha) {
  print("The regression model is statistically significant.")
} else {
  print("The regression model is not statistically significant.")
}

# The overall F-test indicates that the regression model is statistically
# significant at the 5% level (F = 365.1, p-value < 0.001).
# Therefore, we reject the null hypothesis that all slope coefficients
# are simultaneously equal to zero.
# At least one explanatory variable contributes to explaining
# the variation in log-transformed nightly prices.


# 3.4. Joint significance of explanatory variables

# Estimate the restricted model by excluding the variables
# related to host characteristics and reputation.
restricted_model <- lm(log_price ~ accommodates + bedrooms + bathrooms +
                         n_amenities + dist_center + rating_location,
                       data = train)

# Compare the restricted model with the baseline model
# using a partial F-test.
joint_test <- anova(restricted_model, model1)

# Display the results of the joint significance test.
joint_test

# The inclusion of host-related variables reduces the residual sum
# of squares (RSS) from 985.54 to 924.98, representing a reduction
# of approximately 6.14%.

# The partial F-test is statistically significant (F = 96.519, p-value < 0.001).
# Therefore, we reject the null hypothesis that the four host-related
# coefficients are simultaneously equal to zero.

# Host characteristics and reputation jointly contribute to explaining
# the variation in log-transformed nightly prices, after controlling
# for property characteristics and location.

# Although the overall rating is individually insignificant at the 5% level,
# the group of host-related variables is jointly significant.

# 3.5. Goodness of fit (R-squared and adjusted R-squared)

# Extract the coefficient of determination (R-squared).
r_squared <- summary(model1)$r.squared

# Extract the adjusted coefficient of determination.
adjusted_r_squared <- summary(model1)$adj.r.squared

# Express both goodness-of-fit measures as percentages
# and round the results to two decimal places.
round(r_squared * 100, 2)
round(adjusted_r_squared * 100, 2)

# The baseline model explains 38.24% of the variation in log-transformed
# nightly prices in the training dataset.

# The adjusted R-squared is 38.13%, accounting for the number
# of explanatory variables included in the model.

# The remaining 61.76% of the variation is unexplained by the baseline model.
# Alternative model specifications will be evaluated to investigate
# whether additional variables and functional forms improve model fit.


# -----------------------------------------------------------------------------
# 4. MODEL DIAGNOSTICS AND CORRECTIONS
# -----------------------------------------------------------------------------

# 4.1. Functional form specification (Ramsey RESET test)

# Apply the Ramsey RESET test to the baseline regression model
# to detect potential functional form misspecification.
reset_test <- resettest(model1)

# Display the results of the RESET test.
reset_test

# Extract and display the p-value associated with the RESET test.
reset_p_value <- reset_test$p.value
reset_p_value

# Check whether there is evidence of model misspecification
# at the 5% significance level.
if (reset_p_value < alpha) {
  print("Evidence of model misspecification detected.")
} else {
  print("No significant evidence of model misspecification detected.")
}
# The Ramsey RESET test is statistically significant
# (RESET = 32.719, p-value < 0.001).

# Therefore, we reject the null hypothesis that the coefficients
# of the additional nonlinear terms are jointly equal to zero.

# The results suggest that the baseline model may suffer from
# functional form misspecification.

# Alternative functional forms, nonlinear terms and additional
# explanatory variables will be investigated to improve the model.


# 4.1.1. Alternative specification with a quadratic distance term

# The exploratory analysis conducted in Part A suggests a potentially
# nonlinear relationship between distance from the city centre
# and nightly prices.

# Extend the baseline model by introducing a quadratic distance term
# while retaining the original linear term.
model_q <- lm(log_price ~ accommodates + bedrooms + bathrooms + n_amenities +
                host_years + rating + rating_clean + n_reviews +
                dist_center + rating_location + I(dist_center^2),
              data = train)

# Display the estimation results of the quadratic model.
summary(model_q)

# Repeat the Ramsey RESET test to assess the functional form
# of the quadratic model.
reset_test_q <- resettest(model_q)
reset_test_q

# Extract and display the p-value of the RESET test.
reset_p_value_q <- reset_test_q$p.value
reset_p_value_q

# Check whether the quadratic model still shows evidence
# of functional form misspecification.
if (reset_p_value_q < alpha) {
  print("Evidence of misspecification detected in the quadratic model.")
} else {
  print("No significant evidence of misspecification in the quadratic model.")
}

# The quadratic distance term is statistically significant (p-value < 0.001),
# supporting a nonlinear relationship between distance from the city centre
# and log-transformed nightly prices.

# The negative linear coefficient and the positive quadratic coefficient
# indicate a U-shaped relationship, with an estimated minimum at 6.85 km
# from the city centre, holding the other explanatory variables constant.

# The inclusion of the quadratic term increases R-squared from 38.24% to 40.86%
# and adjusted R-squared from 38.13% to 40.75%.
# The residual standard error decreases from 0.3961 to 0.3876.

# The overall rating becomes statistically significant, while the location
# rating becomes statistically insignificant at the 5% significance level.

# However, the Ramsey RESET test remains statistically significant
# (RESET = 24.731, p-value < 0.001).
# Therefore, we reject the null hypothesis again.

# Although the quadratic specification improves model fit, evidence of
# functional form misspecification remains. Further model extensions
# will be investigated in Section 5.


# 4.2. Detection of influential observations (Cook's distance)

# Calculate Cook's distance for each observation in the baseline model.
cook_distance <- cooks.distance(model1)

# Extract the number of observations used in the regression.
n <- nobs(model1)

# Define the conventional Cook's distance threshold (4/n).
cook_threshold <- 4 / n
cook_threshold

# Identify potentially influential observations.
influential_observations <- cook_distance > cook_threshold

# Count the number of observations exceeding the threshold.
sum(influential_observations)

# Calculate the percentage of potentially influential observations.
round(sum(influential_observations) / n * 100, 2)

# Display the first six listing IDs of potentially influential observations.
head(train$id[influential_observations])

# A total of 378 observations (6.40% of the training dataset)
# exceed the conventional Cook's distance threshold.

# These observations will be retained in the baseline model.
# Their influence on the estimated coefficients will be assessed
# through a sensitivity analysis in Section 5.5.

# 4.3. Multicollinearity (VIF and GVIF)

# Calculate the Variance Inflation Factor (VIF) for each explanatory
# variable in the baseline regression model.
vif_values <- vif(model1)

# Display the VIF values rounded to two decimal places.
round(vif_values, digits = 2)

# Identify the highest VIF value.
max(vif_values)

# Identify explanatory variables with potentially problematic
# multicollinearity using a VIF threshold of 5.
vif_obs <- vif_values >= 5

# Display only the variables with VIF values greater than or equal to 5.
vif_values[vif_obs]

# All VIF values are below the conventional threshold of 5,
# indicating no major multicollinearity concerns in the baseline model.

# The highest VIF is observed for rating (3.31), followed by
# rating_clean (2.75) and bedrooms (2.40).

# Although some explanatory variables share information, the VIF values
# do not indicate severe multicollinearity.
# Therefore, no explanatory variables are removed at this stage.

# 4.3.1. Multicollinearity in the quadratic model

# Calculate VIF values for the quadratic regression model.
vif_values_q <- vif(model_q)

# Display the VIF values rounded to two decimal places.
round(vif_values_q, digits = 2)

# Identify the highest VIF value.
max(vif_values_q)

# Identify variables with potentially problematic multicollinearity.
vif_obs_q <- vif_values_q >= 5

# Display only the variables with VIF values greater than or equal to 5.
vif_values_q[vif_obs_q]

# The introduction of the quadratic distance term increases the VIF
# of dist_center to 10.98 and its squared term to 10.40.

# This represents structural multicollinearity, which is common
# in polynomial regression models.

# Both terms are retained to preserve the quadratic specification.
# Mean centering is optional and may improve the interpretation
# of the linear coefficient without changing the model fit.


# 4.4. Heteroskedasticity (Breusch-Pagan and White tests)

# 4.4.1. Graphical analysis of residuals

# Create a separate dataset containing the original training data,
# the residuals and the fitted values of the baseline model.
model_diagnostics <- train %>%
  mutate(residuals_model1 = residuals(model1),
         fitted_model1 = fitted(model1))

# Plot the residuals against the fitted values to visually investigate
# whether the variance of the residuals remains approximately constant.
ggplot(model_diagnostics, aes(x = fitted_model1, y = residuals_model1)) +
  geom_point(alpha = 0.3) +
  geom_hline(yintercept = 0, colour = "red") +
  labs(title = "Residuals vs Fitted Values",
       x = "Fitted Log Prices",
       y = "Residuals")

# The residuals are generally scattered around zero, with most observations
# concentrated between fitted log prices of approximately 4.5 and 5.5.

# Although no clear funnel-shaped pattern is observed, the dispersion
# of residuals appears to vary across some ranges of fitted values.

# Several extreme residuals are also visible, while negative residuals
# appear to be more frequent at the highest fitted values.

# Formal heteroskedasticity tests are required to determine whether
# the assumption of constant error variance is violated.

# 4.4.2. Breusch-Pagan test

# Apply the Breusch-Pagan test to detect heteroskedasticity
# in the baseline regression model.
bp_test <- bptest(model1)

# Display the results of the Breusch-Pagan test.
bp_test

# Extract and display the p-value.
bp_p_value <- bp_test$p.value
bp_p_value

# Check whether the null hypothesis of homoskedasticity
# can be rejected at the 5% significance level.
if (bp_p_value < alpha) {
  print("Evidence of heteroskedasticity detected.")
} else {
  print("No significant evidence of heteroskedasticity detected.")
}

# 4.4.3. White test

# Apply the simplified version of the White test using the fitted
# values and their squared term, as presented in Seminar 5.
white_test <- bptest(model1, ~ fitted_model1 + I(fitted_model1^2),
                     data = model_diagnostics)

# Display the results of the White test.
white_test

# Extract and display the p-value.
white_p_value <- white_test$p.value
white_p_value

# Check whether the null hypothesis of homoskedasticity
# can be rejected at the 5% significance level.
if (white_p_value < alpha) {
  print("Evidence of heteroskedasticity detected.")
} else {
  print("No significant evidence of heteroskedasticity detected.")
}

# The simplified White test is statistically significant
# (BP = 47.494, df = 2, p-value < 0.001).

# Therefore, we reject the null hypothesis of homoskedasticity
# at the 5% significance level.

# Both the Breusch-Pagan and the simplified White tests provide
# strong evidence of heteroskedasticity in the baseline model.

# Heteroskedasticity-robust standard errors will be applied
# to obtain more reliable statistical inference.

# 4.5. Heteroskedasticity-robust standard errors

# Compute the heteroskedasticity-consistent covariance matrix
# using the HC1 estimator.
robust_vcov <- vcovHC(model1, type = "HC1")

# Recalculate the coefficient tests using robust standard errors.
robust_results <- coeftest(model1, vcov. = robust_vcov)

# Display the regression coefficients, robust standard errors,
# t-statistics and p-values.
robust_results

# The HC1 correction leaves the estimated regression coefficients
# unchanged while adjusting their standard errors, t-statistics
# and corresponding p-values.

# Most robust standard errors are higher than their conventional
# counterparts, indicating differences in the estimated precision
# of the regression coefficients.

# The p-value of rating increases from 0.0829 to 0.1806,
# making it statistically insignificant even at the 10% level.

# The statistical significance of bathrooms and rating_location
# decreases, although both remain significant at the 5% level.

# Overall, 9 out of 10 explanatory variables remain statistically
# significant at the 5% level after applying the HC1 correction.

# Robust standard errors will be used for subsequent coefficient
# inference to account for heteroskedasticity.

# 4.5.1. Comparison of conventional and robust standard errors

# Create a comparison table containing conventional and robust
# standard errors and their corresponding p-values.
robust_comparison <- data.frame(
  Estimate = coefficients_table[, 1],
  Conventional_SE = coefficients_table[, 2],
  Robust_SE = robust_results[, 2],
  Conventional_p_value = coefficients_table[, 4],
  Robust_p_value = robust_results[, 4]
)

# Display the comparison table rounded to six decimal places.
round(robust_comparison, digits = 6)

# 4.6. Dependence across observations and clustered standard errors


# The dataset consists of cross-sectional observations collected
# on the same date, without a meaningful temporal ordering.
# Therefore, the Durbin-Watson and Breusch-Godfrey tests are not
# appropriate for the current analysis.

# However, multiple listings may belong to the same host,
# potentially introducing within-host correlation between errors.

# 4.6.1. Identification of repeated hosts

# Calculate the number of unique hosts in the training dataset.
unique_hosts <- length(unique(train$host_id))
unique_hosts

# Count the number of listings associated with each host.
listings_per_host <- table(train$host_id)

# Identify the number of hosts managing multiple listings.
multiple_listing_hosts <- sum(listings_per_host > 1)
multiple_listing_hosts

# Determine the maximum number of listings managed by a single host.
max(listings_per_host)

# Calculate the percentage of listings belonging to hosts
# who manage multiple properties in the training dataset.
multiple_listing_percentage <- sum(listings_per_host[listings_per_host > 1]) /
  nrow(train) * 100
round(multiple_listing_percentage, 2)

# The training dataset contains 5908 listings managed by 2417 unique hosts.
# Among them, 767 hosts manage more than one listing,
# with a maximum of 136 listings managed by a single host.

# Approximately 72.07% of the listings belong to hosts managing
# multiple properties within the training sample.

# This concentration of listings raises the possibility of within-host
# error correlation, motivating the use of cluster-robust standard errors.

# 4.6.2. Cluster-robust standard errors at the host level

# Compute the cluster-robust covariance matrix at the host level
# to account for heteroskedasticity and potential within-host correlation.
clustered_vcov <- vcovCL(model1, cluster = train$host_id, type = "HC1")

# Recalculate coefficient tests using cluster-robust standard errors.
clustered_results <- coeftest(model1, vcov. = clustered_vcov,
                              df = unique_hosts - 1)

# Display the estimated coefficients, clustered standard errors,
# t-statistics and p-values.
clustered_results

# 4.7. Normality of residuals (Jarque-Bera test and Q-Q plot)

# 4.7.1. Graphical analysis of residual distribution

# Plot the histogram of residuals to examine their distribution,
# symmetry and potential deviations from normality.
ggplot(model_diagnostics, aes(x = residuals_model1)) +
  geom_histogram(bins = 30, fill = "lightblue", colour = "white") +
  labs(title = "Distribution of Residuals",
       x = "Residuals",
       y = "Frequency")

# Construct a normal Q-Q plot to compare the empirical quantiles
# of the residuals with the theoretical quantiles of a normal distribution.
ggplot(model_diagnostics, aes(sample = residuals_model1)) +
  stat_qq() +
  stat_qq_line(colour = "red") +
  labs(title = "Normal Q-Q Plot of Residuals",
       x = "Theoretical Quantiles",
       y = "Sample Quantiles")

# The histogram shows an approximately bell-shaped distribution
# of residuals concentrated around zero, with a longer right tail
# suggesting positive skewness.

# The Q-Q plot indicates that the residuals closely follow
# the theoretical normal distribution in the central region.

# However, deviations from the reference line are observed in both tails,
# particularly in the upper tail, where several extreme positive
# residuals are present.

# These findings suggest departures from normality.
# The Jarque-Bera test will be used to formally assess this assumption.

# 4.7.2. Jarque-Bera test

# The Shapiro-Wilk test is not applied because the sample size
# exceeds the maximum of 5000 observations supported by shapiro.test().

# Apply the Jarque-Bera test to assess the normality of residuals
# based on their skewness and kurtosis.
jb_test <- jarque.bera.test(model_diagnostics$residuals_model1)

# Display the results of the Jarque-Bera test.
jb_test

# Extract and display the p-value.
jb_p_value <- jb_test$p.value
jb_p_value

# Check whether the null hypothesis of normality
# can be rejected at the 5% significance level.
if (jb_p_value < alpha) {
  print("Evidence of non-normality detected in the residuals.")
} else {
  print("No significant evidence of non-normality detected.")
}

# The Jarque-Bera test is statistically significant
# (JB = 1196.9, df = 2, p-value < 0.001).

# Therefore, we reject the null hypothesis of normally distributed
# residuals at the 5% significance level.

# This result is consistent with the graphical analysis, particularly
# the deviations observed in the upper tail of the Q-Q plot.

# Given the relatively large sample size (5908 observations),
# asymptotic inference may still be appropriate under suitable conditions.

# Robust standard errors are used to account for heteroskedasticity.
# The departure from normality is documented as a limitation.


# 4.8. Summary of diagnostic tests and applied corrections

# Create a summary table containing the main diagnostic results
# and the corrective measures considered for each issue.
diagnostic_summary <- data.frame(
  Test = c(
    "Ramsey RESET",
    "Ramsey RESET - Quadratic model",
    "Cook's distance",
    "Maximum VIF - Baseline model",
    "Maximum VIF - Quadratic model",
    "Breusch-Pagan",
    "White (simplified)",
    "Hosts with multiple listings",
    "Jarque-Bera"
  ),
  Statistic = round(c(
    reset_test$statistic,
    reset_test_q$statistic,
    sum(influential_observations),
    max(vif_values),
    max(vif_values_q),
    bp_test$statistic,
    white_test$statistic,
    multiple_listing_hosts,
    jb_test$statistic
  ), 3),
  P_value = c(
    reset_p_value,
    reset_p_value_q,
    NA,
    NA,
    NA,
    bp_p_value,
    white_p_value,
    NA,
    jb_p_value
  ),
  Conclusion = c(
    "Evidence of misspecification",
    "Misspecification persists",
    "Potentially influential observations",
    "No major multicollinearity",
    "Structural multicollinearity",
    "Heteroskedasticity detected",
    "Heteroskedasticity detected",
    "Potential within-host dependence",
    "Non-normality detected"
  ),
  Action = c(
    "Investigate alternative specifications",
    "Investigate further model extensions",
    "Perform sensitivity analysis",
    "Retain explanatory variables",
    "Retain polynomial terms",
    "Apply HC1 robust standard errors",
    "Apply HC1 robust standard errors",
    "Consider host-clustered standard errors",
    "Use asymptotic inference with caution"
  ),
  row.names = NULL
)

# Display very small p-values in a readable format.
diagnostic_summary$P_value <- format.pval(
  diagnostic_summary$P_value, digits = 3, eps = 0.001
)

# Display the diagnostic summary table.
diagnostic_summary

# Overall diagnostic conclusions

# The baseline model exhibits evidence of functional form
# misspecification, heteroskedasticity and non-normal residuals.

# No major multicollinearity issues were identified in the baseline
# model, although structural multicollinearity was observed after
# introducing the quadratic distance term.

# Heteroskedasticity-robust standard errors were applied to improve
# statistical inference. Potential within-host dependence was also
# identified as an additional consideration.

# Alternative model specifications and robustness checks will be
# investigated in the following section to improve model performance
# and assess the stability of the estimated coefficients.

# -----------------------------------------------------------------------------
# 5. MODEL EXTENSIONS AND ROBUSTNESS CHECKS
# -----------------------------------------------------------------------------

# 5.1. Log-log model specification

# Introduce logarithmic transformations for selected explanatory variables
# to investigate nonlinear relationships and estimate price elasticities.

# Accommodation capacity is log-transformed to capture relative changes
# in the number of guests that a property can accommodate.

# The number of reviews is log-transformed to account for its right-skewed
# distribution and the potentially diminishing importance of additional reviews.

# Distance from the city centre is log-transformed to investigate
# a nonlinear relationship between accessibility and nightly prices.

# Verify that all selected variables contain strictly positive values
# before applying logarithmic transformations.
min(train$accommodates)
min(train$n_reviews)
min(train$dist_center)
# All selected explanatory variables contain strictly positive values.
# Therefore, logarithmic transformations can be applied without
# excluding observations from the training dataset.

# Estimate a mixed log-log and log-linear regression model
# using the same explanatory variables as the baseline model.
model_log <- lm(log_price ~ log(accommodates) + bedrooms + bathrooms +
                  n_amenities + host_years + rating + rating_clean +
                  log(n_reviews) + log(dist_center) + rating_location,
                data = train)

# Display the estimation results of the log-transformed model.
summary(model_log)

# Apply the Ramsey RESET test to evaluate the functional specification
# of the log-transformed model.
reset_test_log <- resettest(model_log)
reset_test_log

# Extract and display the p-value associated with the RESET test.
reset_p_value_log <- reset_test_log$p.value
reset_p_value_log

# Check whether the logarithmic specification shows evidence
# of functional form misspecification.
if (reset_p_value_log < alpha) {
  print("Evidence of misspecification detected in the logarithmic model.")
} else {
  print("No significant evidence of misspecification detected.")
}

# 5.1.1. Economic interpretation of the log-transformed model

# Extract the coefficients of the log-transformed explanatory variables.
# These coefficients represent elasticities.
elasticities <- coef(model_log)[c("log(accommodates)",
                                  "log(n_reviews)",
                                  "log(dist_center)")]

# Display the estimated elasticities.
round(elasticities, digits = 4)

# Extract the coefficients of the explanatory variables
# that remain in their original measurement units.
linear_coefficients <- coef(model_log)[c("bedrooms", "bathrooms",
                                         "n_amenities", "host_years",
                                         "rating", "rating_clean",
                                         "rating_location")]

# Convert the coefficients of the non-log-transformed variables
# into exact percentage changes for a one-unit increase.
percentage_changes_log <- round((exp(linear_coefficients) - 1) * 100, 2)

# Display the estimated percentage changes.
percentage_changes_log

# The logarithmic specification improves the explanatory power
# of the baseline model without increasing the number of predictors.

# Adjusted R-squared increases from 38.13% to 43.47%,
# while the residual standard error decreases from 0.3961 to 0.3786.

# A 1% increase in accommodation capacity is associated
# with an approximately 0.312% increase in nightly prices.

# A 1% increase in the number of reviews is associated
# with an approximately 0.066% decrease in nightly prices.

# A 1% increase in distance from the city centre is associated
# with an approximately 0.211% decrease in nightly prices,
# holding all other explanatory variables constant.

# The overall rating becomes statistically significant,
# while the location rating is no longer significant at the 5% level
# based on conventional standard errors.

# However, the Ramsey RESET test remains statistically significant
# (RESET = 9.3803, p-value < 0.001), suggesting that further
# improvements in model specification should be investigated.


# 5.2. Polynomial model specification (quadratic terms)

# The quadratic model was previously estimated in Section 4.1.1
# to investigate potential functional form misspecification.
# The existing model is reused for further economic interpretation.

# Extract the coefficients of the linear and quadratic distance terms.
beta_linear <- coef(model_q)[["dist_center"]]
beta_quadratic <- coef(model_q)[["I(dist_center^2)"]]

# Display the estimated coefficients.
beta_linear
beta_quadratic

# Calculate the turning point of the quadratic relationship.
turning_point <- -beta_linear / (2 * beta_quadratic)

# Display the turning point in kilometres.
round(turning_point, digits = 2)

# Verify whether the turning point lies within the observed
# range of distances in the training dataset.
range(train$dist_center)

# Count the observations located beyond the turning point.
sum(train$dist_center > turning_point)

# Calculate the percentage of observations beyond the turning point.
round(mean(train$dist_center > turning_point) * 100, 2)

# Display the adjusted R-squared of the quadratic model.
round(summary(model_q)$adj.r.squared * 100, 2)

# The negative linear coefficient and the positive quadratic coefficient
# indicate a U-shaped relationship between distance from the city centre
# and the predicted log price, holding all other variables constant.

# The estimated turning point is approximately 6.85 km from the city centre.
# Predicted prices decrease up to this distance and increase beyond it.

# The turning point lies within the observed distance range.
# However, only 421 observations (7.13% of the training sample) are located
# beyond this point. Therefore, the upward trend should be interpreted
# with caution.

# The quadratic specification improves the adjusted R-squared from 38.13%
# to 40.75% compared with the baseline model. However, the logarithmic
# specification provides a better in-sample fit, with an adjusted R-squared
# of 43.47%.

# The Ramsey RESET test still indicates potential misspecification.
# Further model extensions will therefore be investigated.


# 5.3. Dummy variables and reference categories

# 5.3.1. Inspection of binary and categorical explanatory variables

# Examine the frequency distribution of binary variables
# before including them in the regression model.

table(train$shared_bath)
table(train$private_room)
table(train$superhost)
table(train$multi_host)

# Examine the distribution of listings across Vienna's districts.
table(train$district)

# Identify the number of distinct districts in the training dataset.
length(unique(train$district))

# Inspect the current data type of the district variable.
class(train$district)

# All four dummy variables are already encoded as binary indicators
# taking values of 0 and 1 and can be included directly in the model.

# The district variable contains 23 distinct geographical categories.
# It will be converted into a factor before being included in the model
# to allow for district-specific price differences.


# 5.3.2. Regression model with dummy variables

# Extend the logarithmic regression model by including binary variables
# related to accommodation type, bathroom facilities and host characteristics.

# The reference category for each dummy variable is represented
# by observations taking the value of zero.

model_dummy <- lm(log_price ~ log(accommodates) + bedrooms + bathrooms +
                    n_amenities + host_years + rating + rating_clean +
                    log(n_reviews) + log(dist_center) + rating_location +
                    shared_bath + private_room + superhost + multi_host,
                  data = train)

# Display the estimation results of the extended regression model.
summary(model_dummy)

# Apply the Ramsey RESET test to investigate whether the inclusion
# of dummy variables improves the functional specification.
reset_test_dummy <- resettest(model_dummy)
reset_test_dummy

# Extract and display the p-value associated with the RESET test.
reset_p_value_dummy <- reset_test_dummy$p.value
reset_p_value_dummy

# Check for evidence of functional form misspecification
# at the 5% significance level.
if (reset_p_value_dummy < alpha) {
  print("Evidence of misspecification detected in the dummy variable model.")
} else {
  print("No significant evidence of misspecification detected.")
}
# The inclusion of four dummy variables increases the adjusted R-squared
# from 43.47% to 49.82%, improving the explanatory power of the model.

# The residual standard error decreases from 0.3786 to 0.3567,
# indicating an improvement in the in-sample fit.

# All four dummy variables are statistically significant at the 1% level
# according to the conventional t-tests.

# However, the Ramsey RESET test still rejects the null hypothesis
# of correct functional specification at the 5% significance level.
# Further model extensions will be investigated.

# 5.3.3. Interpretation of dummy variable coefficients

# Extract the estimated coefficients of the four dummy variables
# included in the extended regression model.
dummy_coefficients <- coef(model_dummy)[c("shared_bath",
                                          "private_room",
                                          "superhost",
                                          "multi_host")]

# Display the estimated dummy variable coefficients.
dummy_coefficients

# Convert the estimated coefficients into exact percentage differences
# relative to their respective reference categories.
dummy_percentage_changes <- (exp(dummy_coefficients) - 1) * 100

# Display the estimated percentage differences rounded to two decimal places.
round(dummy_percentage_changes, digits = 2)
# Holding all other explanatory variables constant, the estimated
# percentage differences in geometric mean nightly prices are as follows.

# Listings with shared bathrooms are approximately 30.31% cheaper
# than comparable listings with private bathrooms.

# Private rooms are approximately 15.87% cheaper than entire homes
# or apartments with otherwise similar characteristics.

# Listings managed by Superhosts are approximately 9.61% more expensive
# than comparable listings managed by non-Superhosts.

# Listings managed by hosts with multiple properties are approximately
# 5.56% cheaper than comparable listings managed by single-property hosts.

# Among the four dummy variables, shared bathroom facilities exhibit
# the largest estimated negative association with nightly prices.

# 5.3.4. Joint significance of dummy variables

# Test whether the four dummy variables jointly contribute
# to explaining the variation in log-transformed nightly prices.

# H0: All four dummy variable coefficients are equal to zero.
# H1: At least one dummy variable coefficient differs from zero.

# Compare the restricted logarithmic model with the unrestricted
# model containing the four additional dummy variables.
joint_test_dummy <- anova(model_log, model_dummy)

# Display the results of the partial F-test.
joint_test_dummy

# Extract and display the p-value associated with the joint F-test.
joint_p_value_dummy <- joint_test_dummy[2, "Pr(>F)"]
joint_p_value_dummy

# Evaluate the joint statistical significance of the dummy variables
# at the 5% significance level.
if (joint_p_value_dummy < alpha) {
  print("The dummy variables are jointly statistically significant.")
} else {
  print("The dummy variables are not jointly statistically significant.")
}

# The partial F-test yields an F-statistic of 187.52 and a p-value
# below 0.001, leading to the rejection of the null hypothesis.

# The inclusion of the four dummy variables reduces the residual
# sum of squares from 845.25 to 749.81, a decrease of approximately 11.29%.

# The dummy variables are jointly statistically significant and improve
# the explanatory power of the logarithmic regression model.
# Therefore, they will be retained in subsequent model specifications.


# 5.3.5. District fixed effects and reference category

# Convert the district variable into a categorical factor.
train$district <- factor(train$district)

# Set Innere Stadt as the reference category because it represents
# the historic city centre of Vienna.
train$district <- relevel(train$district, ref = "Innere Stadt")

# Ensure consistent factor levels across the training and testing datasets
# to prevent inconsistencies during out-of-sample prediction.
test$district <- factor(test$district, levels = levels(train$district))

# Display the district levels and verify the reference category.
levels(train$district)

# Check whether the factor conversion introduced any missing values.
sum(is.na(train$district))
sum(is.na(test$district))

# Extend the previous regression model by including district fixed effects
# to account for geographical differences in nightly prices.
model_district <- lm(log_price ~ log(accommodates) + bedrooms + bathrooms +
                       n_amenities + host_years + rating + rating_clean +
                       log(n_reviews) + log(dist_center) + rating_location +
                       shared_bath + private_room + superhost + multi_host +
                       district, data = train)

# Display the estimation results of the model with district fixed effects.
summary(model_district)

# Test the joint significance of the district dummy variables
# by comparing the restricted and unrestricted regression models.
joint_test_district <- anova(model_dummy, model_district)
joint_test_district

# Extract the estimated coefficients associated with district fixed effects.
district_coefficients <- coef(model_district)[grep("^district",
                                                   names(coef(model_district)))]

# Convert district coefficients into percentage differences
# relative to the reference district, Innere Stadt.
district_percentage_changes <- (exp(district_coefficients) - 1) * 100

# Display the percentage differences in ascending order.
sort(round(district_percentage_changes, digits = 2))

# The inclusion of district fixed effects increases the adjusted R-squared
# from 49.82% to 51.94% and reduces the residual standard error
# from 0.3567 to 0.3491.

# The partial F-test (F = 12.859, p < 0.001) indicates that district
# fixed effects are jointly statistically significant.

# All district coefficients are negative relative to Innere Stadt.
# Ottakring, Brigittenau and Hernals exhibit the largest estimated price
# differences (-33.46%, -33.38% and -33.09%, respectively),
# holding all other explanatory variables constant.

# Josefstadt is the only district whose estimated price difference
# (-4.00%) is not statistically significant at the 5% level.

# These findings support retaining district fixed effects
# in subsequent model specifications.


# 5.4. Interaction terms

# Investigate whether the price elasticity of accommodation capacity
# differs between private rooms and entire homes or apartments.

# Extend the previous model by introducing an interaction term
# between log-transformed accommodation capacity and room type.
model_interaction <- lm(log_price ~ log(accommodates) + bedrooms + bathrooms +
                          n_amenities + host_years + rating + rating_clean +
                          log(n_reviews) + log(dist_center) + rating_location +
                          shared_bath + private_room + superhost + multi_host +
                          district + log(accommodates):private_room,
                        data = train)

# Display the estimation results of the interaction model.
summary(model_interaction)

# Test whether the interaction term significantly improves the model.
joint_test_interaction <- anova(model_district, model_interaction)
joint_test_interaction

# Extract the coefficients required to calculate the price elasticity
# of accommodation capacity for each room type.
beta_capacity <- coef(model_interaction)[["log(accommodates)"]]
beta_interaction <- coef(model_interaction)[["log(accommodates):private_room"]]

# Calculate the elasticity for entire homes or apartments.
elasticity_entire_home <- beta_capacity

# Calculate the elasticity for private rooms by adding
# the interaction coefficient to the baseline elasticity.
elasticity_private_room <- beta_capacity + beta_interaction

# Display the estimated elasticities for both accommodation types.
round(elasticity_entire_home, digits = 4)
round(elasticity_private_room, digits = 4)

# The interaction term is positive and statistically significant
# at the 5% level under conventional inference (p = 0.02325).

# A 1% increase in accommodation capacity is associated with
# an approximate increase in nightly prices of 0.187% for entire
# homes and 0.264% for private rooms, holding other variables constant.

# Although the improvement in adjusted R-squared is marginal,
# the interaction provides additional economic insight into
# differences in pricing patterns across accommodation types.


# 5.5. Sensitivity analysis

# Recalculate Cook's distance for the interaction model to identify
# potentially influential observations under the extended specification.
cook_distance_interaction <- cooks.distance(model_interaction)

# Determine the number of observations used in the interaction model.
n_interaction <- nobs(model_interaction)

# Calculate the conventional Cook's distance threshold (4/n).
cook_threshold_interaction <- 4 / n_interaction
cook_threshold_interaction

# Identify observations exceeding the Cook's distance threshold.
influential_interaction <- cook_distance_interaction > cook_threshold_interaction

# Count the number of potentially influential observations.
sum(influential_interaction)

# Calculate the percentage of potentially influential observations.
round(mean(influential_interaction) * 100, 2)

# Create a separate training dataset excluding potentially influential
# observations while preserving the original training dataset.
train_filtered <- train[!influential_interaction, ]

# Display the dimensions of the filtered training dataset.
dim(train_filtered)

# Re-estimate the interaction model without potentially influential observations.
model_filtered <- update(model_interaction, data = train_filtered)

# Compare coefficient estimates before and after filtering.
round(cbind(Original = coef(model_interaction),
            Filtered = coef(model_filtered)), 4)
# After excluding 320 potentially influential observations (5.42%),
# all regression coefficients retain their original signs.

# Some coefficient magnitudes change noticeably, particularly those
# associated with district effects, ratings and bathrooms.

# The original training dataset is retained to avoid unnecessary
# information loss and potential selection bias.

# 5.6. Alternative model comparison
# Store all regression models in a named list.
models <- list(
  Baseline = model1,
  Quadratic = model_q,
  Logarithmic = model_log,
  Dummy = model_dummy,
  District = model_district,
  Interaction = model_interaction
)

# Compare goodness-of-fit statistics and information criteria.
model_comparison <- data.frame(
  R_squared = sapply(models, function(m) summary(m)$r.squared),
  Adjusted_R_squared = sapply(models, function(m) summary(m)$adj.r.squared),
  RSE = sapply(models, sigma),
  AIC = sapply(models, AIC),
  BIC = sapply(models, BIC)
)

# Display the model comparison table.
round(model_comparison, 4)
# The interaction model achieves the highest adjusted R-squared
# and the lowest residual standard error and AIC.

# The district model achieves the lowest BIC, favouring a more
# parsimonious specification.

# Both models are retained as candidates for final model selection.


# -----------------------------------------------------------------------------
# 6. OPTIMAL MODEL SELECTION
# -----------------------------------------------------------------------------

# 6.1. Model comparison and selection criteria

# Compare the two best-performing models based on adjusted R-squared,
# residual standard error, AIC and BIC.
candidate_models <- model_comparison[c("District", "Interaction"), ]
round(candidate_models, 4)

# Assess the functional specification of both candidate models
# using the Ramsey RESET test before final model selection.
reset_district <- resettest(model_district)
reset_interaction <- resettest(model_interaction)

# Display the RESET test results.
reset_district
reset_interaction
# Both candidate models reject the null hypothesis of correct functional
# specification at the 5% significance level according to the RESET test.

# The interaction model performs better in terms of adjusted R-squared,
# residual standard error and AIC, while the district model has a lower BIC.




# 6.2. Selection of the optimal econometric model

# Assess the interaction term using host-clustered standard errors.
interaction_clustered <- coeftest(model_interaction,
                                  vcov. = vcovCL(model_interaction,
                                                 cluster = train$host_id,
                                                 type = "HC1"),
                                  df = unique_hosts - 1)

interaction_clustered["log(accommodates):private_room", ]

# The interaction term is not statistically significant under
# host-clustered inference (p = 0.1587).

# Given the lower BIC and the marginal improvement in adjusted R-squared
# obtained by adding the interaction, the district model is preferred.
final_model <- model_district

# Display the estimation results of the selected model.
summary(final_model)

# The interaction term loses statistical significance when using
# host-clustered standard errors (p = 0.1587).

# The selected district model explains 52.24% of the variation
# in log-transformed nightly prices, with an adjusted R-squared of 51.94%.

# The remaining functional specification issues identified by the RESET
# test are acknowledged as a limitation of the selected model.


# 6.3. Diagnostic tests for the final model

# Assess multicollinearity using generalized variance inflation factors.
vif_final <- vif(final_model, type = "terms")
round(vif_final, 3)

# Test for heteroskedasticity using the Breusch-Pagan test.
bp_final <- bptest(final_model)
bp_final

# Perform the simplified White test.
fitted_final <- fitted(final_model)
white_final <- bptest(final_model, ~ fitted_final + I(fitted_final^2))
white_final

# Test the normality of residuals using the Jarque-Bera test.
jb_final <- jarque.bera.test(residuals(final_model))
jb_final

# Compute heteroskedasticity-consistent standard errors using HC1.
robust_final <- coeftest(final_model,
                         vcov. = vcovHC(final_model, type = "HC1"))
robust_final

# Compute host-clustered standard errors to account for potential
# dependence between listings managed by the same host.
clustered_final <- coeftest(final_model,
                            vcov. = vcovCL(final_model,
                                           cluster = train$host_id,
                                           type = "HC1"),
                            df = unique_hosts - 1)
clustered_final

# The Breusch-Pagan and White tests confirm heteroskedasticity,
# while the Jarque-Bera test rejects residual normality.

# Moderate multicollinearity is observed for log-transformed distance
# from the city centre, which is retained for its economic relevance.

# Host-clustered standard errors are used for final inference
# to account for heteroskedasticity and potential within-host dependence.

# Functional misspecification remains a limitation of the final model.


# 6.4. Economic and econometric interpretation of the final model

# Extract the coefficients of the final regression model.
final_coefficients <- coef(final_model)

# Display the estimated elasticities of log-transformed variables.
final_elasticities <- final_coefficients[c("log(accommodates)",
                                           "log(n_reviews)",
                                           "log(dist_center)")]

round(final_elasticities, 4)

# Convert the remaining explanatory variable coefficients
# into percentage differences, excluding district fixed effects.
final_linear <- final_coefficients[c("bedrooms", "bathrooms",
                                     "n_amenities", "host_years",
                                     "rating", "rating_clean",
                                     "rating_location", "shared_bath",
                                     "private_room", "superhost",
                                     "multi_host")]

final_percentage_changes <- (exp(final_linear) - 1) * 100
round(final_percentage_changes, 2)

# The final model explains 52.24% of the variation in log-transformed
# nightly prices, with an adjusted R-squared of 51.94%.

# Holding all other explanatory variables constant, a 1% increase
# in accommodation capacity is associated with a 0.1985% increase
# in nightly prices, while a 1% increase in distance from the city
# centre is associated with a 0.1242% decrease.

# A 1% increase in the number of reviews is associated with
# a 0.0696% decrease in nightly prices.

# Each additional bedroom and bathroom is associated with estimated
# price increases of 16.56% and 11.95%, respectively.
# Each additional amenity is associated with a 0.43% increase.

# An additional year of hosting experience is associated with
# a 1.19% increase in nightly prices.

# A one-point increase in overall rating and cleanliness rating
# is associated with price increases of 9.38% and 10.60%, respectively.
# Location rating exhibits an unexpected negative association of 5.01%.

# Shared bathrooms and private rooms are associated with estimated
# price discounts of 31.54% and 15.28%, respectively.

# Superhost status is associated with a price premium of 8.34%,
# while multiple-property ownership is associated with a 5.03% discount.

# Statistical inference is based on host-clustered standard errors.
# These estimates represent conditional associations rather than
# causal relationships.

# -----------------------------------------------------------------------------
# 7. FORECASTING SCENARIO
# -----------------------------------------------------------------------------

# 7.1. Definition of the forecasting scenario and assumptions

# Examine the descriptive statistics of the quantitative explanatory
# variables to define a realistic forecasting scenario.
summary(train[, c("accommodates", "bedrooms", "bathrooms",
                  "n_amenities", "host_years", "rating",
                  "rating_clean", "n_reviews", "dist_center",
                  "rating_location")])
# Define a hypothetical Airbnb apartment located in Leopoldstadt,
# accommodating four guests and managed by a Superhost.

# Quantitative characteristics are selected close to the observed
# sample medians to construct a realistic forecasting scenario.
forecast_scenario <- data.frame(
  accommodates = 4,
  bedrooms = 2,
  bathrooms = 1,
  n_amenities = 35,
  host_years = 4,
  rating = 4.8,
  rating_clean = 4.8,
  n_reviews = 30,
  dist_center = 3,
  rating_location = 4.75,
  shared_bath = 0,
  private_room = 0,
  superhost = 1,
  multi_host = 0,
  district = factor("Leopoldstadt", levels = levels(train$district))
)

# Display the characteristics of the hypothetical listing.
forecast_scenario

# 7.2. Point prediction

# Predict the log-transformed nightly price for the hypothetical listing.
predicted_log_price <- predict(final_model, newdata = forecast_scenario)

# Display the predicted log-transformed nightly price.
round(predicted_log_price, 4)

# 7.3. Confidence interval and prediction interval

# Calculate the 95% confidence interval for the expected log price.
confidence_interval <- predict(final_model,
                               newdata = forecast_scenario,
                               interval = "confidence",
                               level = 0.95)

round(confidence_interval, 4)

# Calculate the 95% prediction interval for an individual listing.
prediction_interval <- predict(final_model,
                               newdata = forecast_scenario,
                               interval = "prediction",
                               level = 0.95)

round(prediction_interval, 4)

# 7.4. Retransformation of predicted prices into euros

# Retransform the predicted log price into euros.
predicted_price <- exp(predicted_log_price)
round(predicted_price, 2)

# Retransform the confidence interval into euros.
confidence_interval_eur <- exp(confidence_interval)
round(confidence_interval_eur, 2)

# Retransform the prediction interval into euros.
prediction_interval_eur <- exp(prediction_interval)
round(prediction_interval_eur, 2)

# 7.5. Economic interpretation of the forecast

# The estimated geometric mean nightly price for the hypothetical
# two-bedroom apartment in Leopoldstadt is EUR 175.65.

# The 95% confidence interval for the conditional geometric mean
# ranges from EUR 168.91 to EUR 182.65.

# The 95% prediction interval for an individual listing ranges
# from EUR 88.51 to EUR 348.58, reflecting additional uncertainty
# associated with individual property characteristics.

# These conventional OLS intervals should be interpreted with caution
# due to heteroskedasticity and potential within-host dependence.

# -----------------------------------------------------------------------------
# 8. OUT-OF-SAMPLE PREDICTIVE PERFORMANCE
# -----------------------------------------------------------------------------

# 8.1. Prediction on the test dataset

# Predict log-transformed nightly prices on the test dataset.
test_log_predictions <- predict(final_model, newdata = test)

# Calculate Duan's smearing factor using the training residuals.
smearing_factor <- mean(exp(residuals(final_model)))
smearing_factor

# Retransform predictions into euros using the smearing correction.
test_predictions <- exp(test_log_predictions) * smearing_factor

# Compare the first six actual and predicted nightly prices.
prediction_results <- data.frame(
  Actual = test$price,
  Predicted = round(test_predictions, 2)
)

head(prediction_results)
# The estimated smearing factor is 1.0713, corresponding to an
# upward adjustment of approximately 7.13% to retransformed predictions.


# 8.2. Root Mean Squared Error (RMSE)

# Calculate the root mean squared error in euros.
rmse <- sqrt(mean((test$price - test_predictions)^2))

# Display the RMSE rounded to two decimal places.
round(rmse, 2)
# The model achieves an out-of-sample RMSE of EUR 74.60.

# 8.3. Mean Absolute Error (MAE)

# Calculate the mean absolute error in euros.
mae <- mean(abs(test$price - test_predictions))

# Display the MAE rounded to two decimal places.
round(mae, 2)
# The model's predicted nightly prices differ from the actual prices
# by an average absolute amount of EUR 42.82.

# 8.4. Mean Absolute Percentage Error (MAPE)

# Calculate the mean absolute percentage error.
mape <- mean(abs((test$price - test_predictions) / test$price)) * 100

# Display the MAPE rounded to two decimal places.
round(mape, 2)
# The model achieves a MAPE of 28.36%, indicating an average
# absolute percentage deviation of 28.36% from actual nightly prices.

# 8.5. Comparison with the naive benchmark model

# Use the mean training price as the naive prediction.
naive_prediction <- mean(train$price)
naive_prediction

# Calculate predictive performance metrics for the naive benchmark.
naive_rmse <- sqrt(mean((test$price - naive_prediction)^2))
naive_mae <- mean(abs(test$price - naive_prediction))
naive_mape <- mean(abs((test$price - naive_prediction) / test$price)) * 100

# Display the benchmark performance metrics.
round(naive_rmse, 2)
round(naive_mae, 2)
round(naive_mape, 2)


# 8.6. Summary of predictive performance

# Construct a comparison table of out-of-sample performance metrics.
performance_summary <- data.frame(
  Metric = c("RMSE", "MAE", "MAPE"),
  Econometric = c(rmse, mae, mape),
  Naive = c(naive_rmse, naive_mae, naive_mape)
)

# Calculate the percentage reduction in prediction errors
# relative to the naive benchmark.
performance_summary$Improvement_pct <- (
  (performance_summary$Naive - performance_summary$Econometric) /
    performance_summary$Naive
) * 100

# Round numerical results to two decimal places.
performance_summary[, 2:4] <- round(performance_summary[, 2:4], 2)

# Display the final performance comparison.
performance_summary

# The final econometric model outperforms the naive benchmark
# across all three out-of-sample performance metrics.

# Compared with the naive benchmark, the model reduces RMSE by 23.15%,
# MAE by 31.67% and MAPE by 39.90%.

# These results demonstrate the predictive value of incorporating
# property characteristics, host reputation and geographical location
# into the econometric model.

# Nevertheless, a MAPE of 28.36% indicates that substantial
# prediction uncertainty remains.

# -----------------------------------------------------------------------------
# 9. ECONOMIC INTERPRETATION AND CONCLUSIONS
# -----------------------------------------------------------------------------

# -----------------------------------------------------------------------------
# 9. ECONOMIC INTERPRETATION AND CONCLUSIONS
# -----------------------------------------------------------------------------

# 9.1. Main economic findings

# The final econometric model explains 52.24% of the variation
# in log-transformed Airbnb nightly prices in Vienna.

# Property characteristics, host reputation and geographical location
# are important determinants of Airbnb pricing.

# Larger accommodation capacity, additional bedrooms and bathrooms,
# better cleanliness ratings and Superhost status are associated
# with higher nightly prices.

# Shared bathrooms, private rooms and greater distance from the city
# centre are associated with lower nightly prices.

# The selected model outperforms the naive benchmark across all three
# predictive performance metrics, achieving an out-of-sample RMSE
# of EUR 74.60, MAE of EUR 42.82 and MAPE of 28.36%.

# 9.2. Comparison with initial hypotheses and existing literature

# Most estimated coefficients are consistent with the initial
# economic hypotheses regarding property characteristics and location.

# The estimated Superhost price premium of 8.34% is consistent
# with the findings of Ert and Fleischer (2019).

# The importance of property size, quality and geographical location
# is consistent with the findings of Gyodi and Nawaro (2021).

# Contrary to initial expectations, the number of reviews and location
# rating exhibit negative associations with nightly prices.

# 9.3. Model limitations and potential sources of bias

# The RESET test indicates potential functional misspecification,
# suggesting that relevant variables or nonlinear relationships
# may remain unaccounted for.

# Heteroskedasticity and non-normal residuals were detected.
# Host-clustered standard errors were used to account for
# heteroskedasticity and potential within-host dependence.

# The cross-sectional dataset does not capture seasonal price variation
# or changes in market conditions over time.

# The estimated relationships should be interpreted as conditional
# associations rather than causal effects.

# 9.4. Directions for future research

# Future research could incorporate seasonal indicators, property size
# in square metres and proximity to public transport and tourist attractions.

# Spatial econometric models could further investigate geographical
# dependence between nearby Airbnb listings.

# Comparing classical econometric models with machine learning algorithms
# could provide further insights into predictive performance.


# -----------------------------------------------------------------------------
# 10. REFERENCES
# -----------------------------------------------------------------------------

# Ert, E., & Fleischer, A. (2019).
# The evolution of trust in Airbnb: A case of home rental.
# Annals of Tourism Research, 75, 279-287.
# https://doi.org/10.1016/j.annals.2019.01.004

# Gyódi, K., & Nawaro, Ł. (2021).
# Determinants of Airbnb prices in European cities:
# A spatial econometrics approach.
# Tourism Management, 86, 104319.
# https://doi.org/10.1016/j.tourman.2021.104319

# Inside Airbnb. (2026).
# Vienna, Austria - Airbnb listings data, September 17, 2026.
# https://insideairbnb.com/get-the-data/