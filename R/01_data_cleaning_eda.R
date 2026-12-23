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


# -----------------------------------------------------------------------------
# 3. EXTREME PRICES (inspection only, nothing is removed here)
# -----------------------------------------------------------------------------

# Distribution of the price
hist(price_num, breaks = 100, 
     main = "Price per night, Vienna", xlab = "Price (EUR)")

# The 10 highest prices
sort(price_num, decreasing = TRUE)[1:10]

# Percentiles: where do the "usual" prices end
quantile(price_num, probs = c(0.01, 0.05, 0.95, 0.99), na.rm = TRUE)

# The 10 most expensive listings: what kind of places are they
top_10 <- vienna_raw %>%
  mutate(price_eur = price_num) %>%
  arrange(desc(price_eur)) %>%
  select(name, room_type, accommodates, bedrooms,
         minimum_nights, number_of_reviews, price_eur) %>%
  head(10)
top_10

# Decision: keep listings with a price of at most 2000 EUR per night.
# Reason: after the other filters, prices rise up to 1788 EUR and then jump
# to 4025 EUR. The 3 listings above the gap host only 2-4 guests, so their
# prices are not plausible. Large, expensive homes are kept.
# Robustness: compare the results with no limit and with a 1000 EUR limit.


# -----------------------------------------------------------------------------
# 4. CLEAN THE DATA
# -----------------------------------------------------------------------------

# Each filter is a documented decision (listings left after each step)

vienna_clean <- vienna_raw %>%
# 12982 listings
  # (1) price from text to number
  mutate(price = as.numeric(gsub("[$,]", "", price))) %>%
  # (2) keep listings with a price (our dependent variable)
  filter(!is.na(price)) %>%
# 9869 listings left
  # (3) at least one review: evidence of real guests, rating available
  filter(number_of_reviews >= 1) %>%
# 8607 listings left
  # (4) short stays only: minimum stay of at most 7 nights
  # (longer minimum stays are priced differently, close to monthly rentals);
  # missing minimum_nights is also removed
  filter(minimum_nights <= 7) %>%                                 
# 7658 listings left
  # (5) drop shared rooms and hotel rooms (too few listings)
  filter(room_type %in% c("Entire home/apt", "Private room")) %>%  
# 7607 listings left
  # (6) extreme prices: see the decision in section 3
  filter(price <= 2000)                                            
# 7604 listings left

# Check the result
nrow(vienna_clean) # number of listings left
summary(vienna_clean$price)     # no NA, maximum below 2000
table(vienna_clean$room_type)   # only two room types
