# =============================================================================
#  Part A – Data cleaning and exploratory data analysis
#  Data: Inside Airbnb, Vienna, snapshot of 17 Sep 2026
# =============================================================================


# -----------------------------------------------------------------------------
# 0. SETUP
# -----------------------------------------------------------------------------

# Installs a package only if it is not installed yet,
# so we do not reinstall everything every time we run the script.
install_if_missing <- function(packages) {
  missing <- packages[!packages %in% rownames(installed.packages())]
  if (length(missing) > 0) install.packages(missing)
}
install_if_missing(c("dplyr"))

library(dplyr) # data manipulation: select, filter, mutate, group_by


# -----------------------------------------------------------------------------
# 1. LOAD THE DATA
# -----------------------------------------------------------------------------

# Read the raw file directly from the .gz archive (no need to unzip it).
# The path is relative to the project folder, so it works on every computer.
vienna_raw <- read.csv("data/raw/vienna_2026-09-17.csv.gz")

# First look at the data
dim(vienna_raw) # number of rows (listings) and columns (variables)
names(vienna_raw) # column names
# The price is our dependent variable (Y): check what it looks like
head(vienna_raw$price) # first 6 values
class(vienna_raw$price) # data type: number or text?
# View(vienna_raw) # opens the table in a new tab, like a spreadsheet


# -----------------------------------------------------------------------------
# 2. CONVERT PRICE FROM TEXT TO NUMBER (test)
# -----------------------------------------------------------------------------

# Remove the "$" sign and the thousands separator "," from the price text
price_text <- gsub("[$,]", "", vienna_raw$price)
head(price_text)

# Convert the cleaned text to a number; empty prices become NA (missing)
price_num <- as.numeric(price_text)
# Check that the conversion worked
head(price_num)
class(price_num)

sum(is.na(price_num)) # number of missing prices
mean(is.na(price_num)) # share of missing prices (0.24 = 24%)
# Summary statistics of the price (missing values are ignored):
# min, quartiles, median, mean, max
summary(price_num)
