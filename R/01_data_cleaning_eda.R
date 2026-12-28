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
install_if_missing(c("dplyr", "caret", "stargazer", "ggplot2", "corrplot"))

library(dplyr) # data manipulation: select, filter, mutate, group_by
library(caret) # train/test
library(stargazer) # tables: descriptive statistics, regressions
library(ggplot2) # charts
library(corrplot) # corelation matrix plot


# -----------------------------------------------------------------------------
# 1. LOAD THE DATA
# -----------------------------------------------------------------------------

# Read the raw file directly from the .gz archive (no need to unzip it).
# The path is relative to the project folder, so it works on every computer.
# The listing id is read as text: it is too long to be stored exactly as a number
vienna_raw <- read.csv("data/raw/vienna_2026-09-17.csv.gz",
                       colClasses = c(id = "character", host_id = "character"))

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


# -----------------------------------------------------------------------------
# 5. CREATE NEW VARIABLES
# -----------------------------------------------------------------------------


# 5.1 Log of price and location rating
vienna_clean <- vienna_clean %>%
  mutate(
    log_price = log(price), # natural logarithm of the price
    rating_location = review_scores_location # shorter, clearer name
  )

summary(vienna_clean$log_price)
summary(vienna_clean$rating_location)

# Compare the two distributions side by side
par(mfrow = c(1, 2))
hist(vienna_clean$price, breaks = 50, main = "Price", xlab = "Price (EUR)")
hist(vienna_clean$log_price, breaks = 50, main = "Log of price", xlab = "log(price)")
par(mfrow = c(1,1))


# 5.2 Numer of bathrooms, extracted from the text
table(vienna_clean$bathrooms_text) # what values do we have?

vienna_clean <- vienna_clean %>%
  mutate(
    # keep only digits and the decimal point "1.5 shared baths" -> 1.5
    bathrooms = as.numeric(gsub("[^0-9.]", "", bathrooms_text)),
    # "Half-bath" has no digit, so we set it to 0.5, half-bath usually means only a toilet and a sink
    bathrooms = if_else(grepl("half-bath", bathrooms_text,ignore.case = TRUE),0.5, bathrooms)
  )
    
#Check the result
table(vienna_clean$bathrooms, useNA = "ifany")


# 5.3 Number of amenities
vienna_clean$amenities[1] # what does the text look like?

# Cut the text at every ", " between two amenities, then count the pieces
vienna_clean <- vienna_clean %>%
  mutate(n_amenities = lengths(strsplit(amenities, '", "', fixed = TRUE)))

# Check the result
summary(vienna_clean$n_amenities)
hist(vienna_clean$n_amenities, breaks = 40,
      main = "Number of amenities", xlab = "Amenities per listing")


# 5.4 Dummy variables (1 = yes, 0 = no)
table(vienna_clean$host_is_superhost, useNA="ifany") # "t" = true, "f" = false

vienna_clean <- vienna_clean %>%
  mutate(
    # private room (1) or entire home (0)
    private_room = if_else(room_type == "Private room", 1, 0),
    # bathroom shared with other people
    shared_bath = if_else(grepl("shared", bathrooms_text, ignore.case = TRUE), 1, 0),
    # the host has the Superhost badge
    superhost = if_else(host_is_superhost == "t", 1, 0),
    # the host has more than one listing in Vienna
    multi_host = if_else(calculated_host_listings_count > 1, 1, 0)
  )

# Check the result
table(vienna_clean$private_room)
table(vienna_clean$shared_bath)
table(vienna_clean$superhost)
table(vienna_clean$multi_host)


# 5.5 Distance to the city center (Stephansplatz), in km
center_lat <- 48.2085
center_lon <- 16.3731

vienna_clean <- vienna_clean %>%
  mutate(
    #one degree of latitude is about 111.2 km
    km_north = (latitude - center_lat) * 111.2,
    # degrees of longitude get shorter away from the equator: cos() corrects this
    km_east = (longitude - center_lon) * 111.2 * cos(center_lat * pi / 180),
    # straight-line distance (Pythagoras)
    dist_center = sqrt(km_north^2 + km_east^2)
  )

# Check the result
summary(vienna_clean$dist_center)
plot(vienna_clean$dist_center, vienna_clean$log_price,
     main = "Price and distance to the center",
     xlab = "Distance (km)", ylab = "log(price)")
  

# 5.6 Shorter names for remaining variables
vienna_clean <- vienna_clean %>%
  mutate(
    host_years = hosts_time_as_host_years, # full years as a host
    rating = review_scores_rating, # overall rating (1-5)
    rating_clean = review_scores_cleanliness, # cleanliness rating (1-5)
    n_reviews = number_of_reviews, # total number of reviews
    district = neighbourhood_cleansed, # Vienna district
    # German letters are broken in the raw file: replace them with 
    # plain letters
    district = gsub("\u00a7", "ss", district),  # Landstrasse
    district = gsub("\u008a", "ae", district),  # Waehring
    district = gsub("\u009a", "oe", district),  # Doebling
    district = gsub("\u009f", "ue", district)   # Rudolfsheim-Fuenfhaus
  )

# Check the result
summary(vienna_clean[, c("host_years", "rating", "rating_clean", "n_reviews")])
sort(table(vienna_clean$district), decreasing = TRUE)


# -----------------------------------------------------------------------------
# 6. MISSING AND IMPOSSIBLE VALUES
# -----------------------------------------------------------------------------

#The columns we keep for the models
model_vars <- c("id", "price", "log_price",
                "accommodates", "bedrooms", "bathrooms", "shared_bath",
                "n_amenities", "private_room",
                "superhost", "host_years", "rating", "rating_clean",
                "n_reviews", "multi_host",
                "dist_center", "district", "rating_location")

# Number of missing values in each column
colSums(is.na(vienna_clean[, model_vars]))

# Number of listings with 0 bathrooms
sum(vienna_clean$bathrooms == 0, na.rm = TRUE)

# Decision: remove these 61 listings (0.8% of the data).
# Reason: 3 have missing values; 58 report 0 bathrooms, but most of them list
# a shower, bathtub, shampoo or soap, so the 0 is a reporting error.
# 0 bedrooms is kept: these are usually studios.
vienna_clean <- vienna_clean %>%
  filter(!is.na(bedrooms), !is.na(bathrooms)) %>% # 7601 listings left
  filter(bathrooms > 0) # 7543 listings left

# Check the result
nrow(vienna_clean)
sum(is.na(vienna_clean[, model_vars])) # must be 0


# 6.1 Length of stay behind each quoted price
vienna_clean <- vienna_clean %>%
  mutate(quote_nights = as.numeric(as.Date(price_quote_checkout_date) -
                                     as.Date(price_quote_checkin_date)))

# Check the result
table(vienna_clean$quote_nights, useNA = "ifany")

# Keep a copy with all quotes, for the robustness check (28-night limit)
vienna_all_quotes <- vienna_clean

# Decision: keep only prices quoted for at most 7 nights.
# Reason: longer quotes have lower nightly prices, and the limit
# matches the one used for minimum_nights.
vienna_clean <- vienna_clean %>%
  filter(quote_nights <= 7) # 7383 listings left

# Columns for the train/test files (host_id and quote_nights: checks only)
export_vars <- c(model_vars, "host_id", "quote_nights")

# Check the result
nrow(vienna_clean)
sum(is.na(vienna_clean[, export_vars])) # must be 0


# -----------------------------------------------------------------------------
# 7. TRAIN / TEST SPLIT
# -----------------------------------------------------------------------------
# Keep only the columns needed by the team
vienna_final <- vienna_clean %>%
  select(all_of(export_vars))
dim(vienna_final) # 7383 listings, 20 columns

# 80% train, 20% test; the seed makes the random split reproducible
set.seed(123)
train_index <- createDataPartition(vienna_final$price, p=0.8, list = FALSE)

train <- vienna_final[train_index, ]
test <- vienna_final[-train_index, ]

# Check the result
dim(train)
dim(test)
summary(train$price) # the two price distributions should be similar
summary(test$price)
sum(test$id %in% train$id) # must be 0: no listing in both sets

# Save the files
# Read them with colClasses = c(id = "character", host_id = "character")
dir.create("data/processed", recursive = TRUE, showWarnings = FALSE)
write.csv(train, "data/processed/train.csv", row.names = FALSE)
write.csv(test, "data/processed/test.csv", row.names = FALSE)


# -----------------------------------------------------------------------------
# 8. EXPLORATORY DATA ANALYSIS
# -----------------------------------------------------------------------------
# All 7383 listings (vienna_final), not only the train set


# 8.1 Variable dictionary

# Source: Inside Airbnb (insideairbnb.com), detailed listings file for Vienna
# Collection: public Airbnb pages, collected automatically (web scraping)
# Period: one snapshot, 17-19 September 2026 (cross-sectional data)
# Frequency: Inside Airbnb publishes a new snapshot about every three months
# Unit of observation: one Airbnb listing

var_dictionary <- tribble(
  ~variable,         ~group,       ~type,          ~unit,     ~description,
  "id",              "Identifier", "identifier",   "-",       "Listing code",
  "price",           "Dependent",  "quantitative", "EUR",     "Price per night, entire listing",
  "log_price",       "Dependent",  "quantitative", "log EUR", "Natural logarithm of price",
  "accommodates",    "Property",   "quantitative", "guests",  "Maximum number of guests",
  "bedrooms",        "Property",   "quantitative", "count",   "Number of bedrooms (0 = usually a studio)",
  "bathrooms",       "Property",   "quantitative", "count",   "Number of bathrooms (0.5 = half-bath)",
  "shared_bath",     "Property",   "dummy",        "0/1",     "1 = shared bathroom",
  "n_amenities",     "Property",   "quantitative", "count",   "Number of listed amenities",
  "private_room",    "Property",   "dummy",        "0/1",     "1 = private room, 0 = entire home",
  "superhost",       "Host",       "dummy",        "0/1",     "1 = host has the Superhost badge",
  "host_years",      "Host",       "quantitative", "years",   "Full years as a host",
  "rating",          "Host",       "quantitative", "1-5",     "Overall guest rating",
  "rating_clean",    "Host",       "quantitative", "1-5",     "Cleanliness rating",
  "n_reviews",       "Host",       "quantitative", "count",   "Total number of reviews",
  "multi_host",      "Host",       "dummy",        "0/1",     "1 = host has several listings in Vienna",
  "dist_center",     "Location",   "quantitative", "km",      "Straight-line distance to Stephansplatz",
  "district",        "Location",   "categorical",  "-",       "Vienna district (23 districts)",
  "rating_location", "Location",   "quantitative", "1-5",     "Location rating",
  "host_id",         "Check only", "identifier",   "-",       "Host code",
  "quote_nights",    "Check only", "quantitative", "nights",  "Length of stay behind the quoted price"
)

# Show the whole table
print(as.data.frame(var_dictionary), right = FALSE)
# Check the result
identical(var_dictionary$variable, names(vienna_final)) # must be TRUE
table(var_dictionary$group, var_dictionary$type) # variables by group and type
str(vienna_final) # how R stores each column


# 8.2 Descriptive statistics
# All numeric variables; codes, district (text) and quote_nights are left out
desc_vars <- setdiff(names(vienna_final),
                     c("id", "host_id", "district", "quote_nights"))

stargazer(as.data.frame(vienna_final[, desc_vars]), type = "text",
          title = "Descriptive statistics", digits = 2,
          summary.stat = c("n", "mean", "sd", "min", "median", "max"))

# Shares used in the comments
mean(vienna_final$price > mean(vienna_final$price)) # above the average price: 0.34
mean(vienna_final$rating >= 4.5) # rating of at least 4.5: 0.83


# 8.3 Distribution of the price
ggplot(vienna_final, aes(price)) +
  geom_histogram(bins = 50, fill = "navy", colour = "white") +
  labs(title = "Price per night", x = "Price (EUR)", y = "Number of listings")

ggplot(vienna_final, aes(log_price)) +
  geom_histogram(bins = 50, fill = "navy", colour = "white") +
  labs(title = "Log of price", x = "log(price)", y = "Number of listings")


# 8.4 Price by Superhost status and room type
ggplot(vienna_final, aes(factor(superhost, labels = c("No", "Yes")), log_price)) +
  geom_boxplot(fill = "lightblue") +
  labs(title = "Price by Superhost status", x = "Superhost", y = "log(price)")

ggplot(vienna_final, aes(factor(private_room, labels = c("Entire home", "Private room")), log_price)) +
  geom_boxplot(fill = "lightblue") +
  labs(title = "Price by room type", x = NULL, y = "log(price)")

# Median price (EUR) in each group
tapply(vienna_final$price, vienna_final$superhost, median)
tapply(vienna_final$price, vienna_final$private_room, median)


# 8.5 Price by distance to the center and capacity
ggplot(vienna_final, aes(dist_center, log_price)) +
  geom_point(colour = "navy", alpha = 0.2) +
  geom_smooth(method = "lm", formula = y ~ x, colour = "red") +
  geom_smooth(method = "loess", formula = y ~ x, colour = "orange") +
  labs(title = "Price and distance to the center", x = "Distance (km)", y = "log(price)")

ggplot(vienna_final, aes(factor(accommodates), log_price)) +
  geom_boxplot(fill = "lightblue") +
  labs(title = "Price by capacity", x = "Maximum number of guests", y = "log(price)")

# Median price (EUR) by distance and by capacity
dist_groups <- cut(vienna_final$dist_center, breaks = c(0, 1, 2, 3, 4, 5, 6, 8, 14))
tapply(vienna_final$price, dist_groups, median)
tapply(vienna_final$price, vienna_final$accommodates, median)
table(vienna_final$accommodates) # listings for each capacity


# 8.6 Correlation matrix
# price is left out: log_price carries the same information
cor_vars <- setdiff(desc_vars, "price")
cor_matrix <- cor(vienna_final[, cor_vars])

# Correlation of each variable with log_price, from highest to lowest
sort(round(cor_matrix[, "log_price"], 2), decreasing = TRUE)

# Plot of the whole matrix
corrplot(cor_matrix, method = "color", type = "upper", diag = FALSE,
         addCoef.col = "black", number.cex = 0.6,
         tl.col = "black", tl.cex = 0.7)


# 8.7 Missing values in the raw data (only the columns we use)
raw_vars <- c("price", "number_of_reviews", "minimum_nights", "room_type",
              "accommodates", "bedrooms", "bathrooms_text", "amenities",
              "host_is_superhost", "hosts_time_as_host_years",
              "calculated_host_listings_count",
              "review_scores_rating", "review_scores_cleanliness",
              "review_scores_location", "latitude", "longitude",
              "neighbourhood_cleansed")

# A value is missing if it is NA or an empty text
is_missing <- is.na(vienna_raw[, raw_vars]) | vienna_raw[, raw_vars] == ""
missing_table <- data.frame(missing = colSums(is_missing),
                            percent = round(100 * colMeans(is_missing), 1))
missing_table[missing_table$missing > 0, ] # only columns with missing values

# Are listings without a price different from the others?
has_price <- !is.na(price_num)
tapply(vienna_raw$number_of_reviews >= 1, has_price, mean) # share with reviews
tapply(vienna_raw$room_type == "Entire home/apt", has_price, mean) # share of entire homes
tapply(vienna_raw$accommodates, has_price, mean) # average capacity


# 8.8 Cleaning steps: listings left after each filter (sections 4 and 6)
cleaning_steps <- tribble(
  ~step,                                  ~listings_left,
  "Raw data",                             12982,
  "Price available",                      9869,
  "At least one review",                  8607,
  "Minimum stay of at most 7 nights",     7658,
  "Entire home or private room",          7607,
  "Price of at most 2000 EUR",            7604,
  "Bedrooms and bathrooms available",     7601,
  "More than 0 bathrooms",                7543,
  "Price quoted for at most 7 nights",    7383
)
cleaning_steps <- cleaning_steps %>%
  mutate(removed = lag(listings_left) - listings_left)
print(as.data.frame(cleaning_steps), right = FALSE)

# Check the result
min(cleaning_steps$listings_left) == nrow(vienna_final) # must be TRUE



# 8.9 Transformations: how each new variable was created
transformations <- tribble(
  ~variable,         ~raw_column,                      ~transformation,
  "price",           "price",                          "Text to number: removed $ and ,",
  "log_price",       "price",                          "Natural logarithm",
  "bathrooms",       "bathrooms_text",                 "Number taken from text; half-bath = 0.5",
  "shared_bath",     "bathrooms_text",                 "1 if the text contains 'shared'",
  "n_amenities",     "amenities",                      "Counted the items in the list",
  "private_room",    "room_type",                      "1 if private room, 0 if entire home",
  "superhost",       "host_is_superhost",              "t/f to 1/0",
  "multi_host",      "calculated_host_listings_count", "1 if more than one listing",
  "dist_center",     "latitude, longitude",            "Straight-line distance in km",
  "district",        "neighbourhood_cleansed",         "Fixed the broken German letters",
  "quote_nights",    "price_quote dates",              "Check-out date minus check-in date"
)
print(as.data.frame(transformations), right = FALSE)
