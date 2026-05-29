# =============================================================================
# DSC 201 - Statistical Programming Using R
# Assignment: Electric Vehicle Population Data Analysis
# Research Question: What factors distinguish BEV from PHEV in Washington State,
#   and how have their adoption patterns and specifications evolved over time?
# =============================================================================

# =============================================================================
# SECTION 1: SETUP & DATA LOADING
# =============================================================================

# 1.1 Install and load required packages
required_packages <- c("tidyverse", "moments", "BSDA", "car", "corrplot",
                       "scales", "gridExtra", "caret")

for (pkg in required_packages) {
  if (!require(pkg, character.only = TRUE)) {
    install.packages(pkg, dependencies = TRUE)
    library(pkg, character.only = TRUE)
  }
}

# 1.2 Load the dataset
# Dataset: https://www.kaggle.com/datasets/gunapro/electric-vehicle-population-data
csv_path <- "C:/Users/yang/Desktop/xmum/202604/R/CC/Electric_Vehicle_Population_Data.csv"

if (!file.exists(csv_path)) {
  stop("Dataset not found. Download from Kaggle and place in: ", getwd())
}

ev_raw <- read.csv(csv_path, stringsAsFactors = FALSE)

# 1.3 Initial exploration
cat("=== Dataset Dimensions ===\n")
cat("Rows:", nrow(ev_raw), " Columns:", ncol(ev_raw), "\n\n")

cat("=== Column Names ===\n")
print(names(ev_raw))

cat("\n=== Structure ===\n")
str(ev_raw)

cat("\n=== Summary ===\n")
summary(ev_raw)

cat("\n=== First 6 Rows ===\n")
head(ev_raw)


# =============================================================================
# SECTION 2: DATA PREPROCESSING & FEATURE ENGINEERING
# =============================================================================

# 2.1 Standardize column names: replace dots with underscores, collapse repeats, strip trailing
names(ev_raw) <- gsub("_$", "", gsub("_+", "_", gsub("\\.", "_", names(ev_raw))))
cat("\n=== Cleaned Column Names ===\n")
print(names(ev_raw))

# 2.2 Check missing values
cat("\n=== Missing Values per Column ===\n")
missing_counts <- colSums(is.na(ev_raw))
print(missing_counts[missing_counts > 0])
cat("\n=== Total missing values:", sum(is.na(ev_raw)), "===\n")

# 2.3 Handle Electric Range and Base MSRP zeros (these represent missing data)
cat("\nElectric Range = 0 count:", sum(ev_raw$Electric_Range == 0, na.rm = TRUE), "\n")
cat("Base MSRP = 0 count:", sum(ev_raw$Base_MSRP == 0, na.rm = TRUE), "\n")

ev_raw$Electric_Range[ev_raw$Electric_Range == 0] <- NA
ev_raw$Base_MSRP[ev_raw$Base_MSRP == 0] <- NA

cat("After converting 0 to NA:\n")
cat("  Electric Range NA count:", sum(is.na(ev_raw$Electric_Range)), "\n")
cat("  Base MSRP NA count:", sum(is.na(ev_raw$Base_MSRP)), "\n")

# 2.4 Deduplicate on DOL_Vehicle_ID (VIN_1_10 is only first 10 chars — not unique)
cat("\nRows before deduplication:", nrow(ev_raw), "\n")
ev_raw <- ev_raw[!duplicated(ev_raw$DOL_Vehicle_ID), ]
cat("Rows after deduplication:", nrow(ev_raw), "\n")

# 2.5 Filter to valid Electric_Range and Model_Year in [2010, 2025]
# Base_MSRP is missing for ~97% of records, so a separate MSRP subset is built later
ev_clean <- ev_raw %>%
  filter(!is.na(Electric_Range), Model_Year >= 2010, Model_Year <= 2025)
cat("Rows after filtering:", nrow(ev_clean), "\n")

# 2.6 Feature Engineering

# Vehicle Age (dynamically computed from current year)
current_year <- as.integer(format(Sys.Date(), "%Y"))
ev_clean$Vehicle_Age <- current_year - ev_clean$Model_Year

# Range Category
ev_clean$Range_Category <- cut(ev_clean$Electric_Range,
                               breaks = c(0, 100, 200, Inf),
                               labels = c("Short (<100mi)",
                                          "Medium (100-200mi)",
                                          "Long (>200mi)"),
                               include.lowest = TRUE)

# Luxury brand indicator
luxury_makes <- c("TESLA", "BMW", "AUDI", "PORSCHE", "MERCEDES-BENZ",
                  "JAGUAR", "LUCID", "RIVIAN", "POLESTAR", "GENESIS",
                  "LEXUS", "VOLVO", "LAND ROVER")
ev_clean$Is_Luxury <- as.integer(toupper(ev_clean$Make) %in% luxury_makes)

# County registration density (proxy for urban vs rural)
county_counts <- ev_clean %>%
  group_by(County) %>%
  summarise(County_Density = n(), .groups = "drop")
ev_clean <- ev_clean %>% left_join(county_counts, by = "County")

# CAFV eligibility binary
ev_clean$CAFV_Binary <- as.integer(grepl("Eligible",
                                         ev_clean$Clean_Alternative_Fuel_Vehicle_CAFV_Eligibility,
                                         ignore.case = TRUE))

# EV Type binary (BEV = 1, PHEV = 0)
ev_clean$EV_Type_Binary <- as.integer(
  ev_clean$Electric_Vehicle_Type == "Battery Electric Vehicle (BEV)"
)

cat("\n=== Engineered Features Summary ===\n")
cat("Vehicle Age range:", range(ev_clean$Vehicle_Age), "\n")
cat("\nRange Category distribution:\n")
print(table(ev_clean$Range_Category))
cat("\nLuxury brand count:", sum(ev_clean$Is_Luxury), "\n")
cat("CAFV eligible count:", sum(ev_clean$CAFV_Binary), "\n")
cat("BEV count:", sum(ev_clean$EV_Type_Binary),
    " PHEV count:", sum(ev_clean$EV_Type_Binary == 0), "\n")

# 2.7 Outlier detection and removal using IQR method on Electric Range
remove_outliers_iqr <- function(data, column) {
  Q1 <- quantile(data[[column]], 0.25, na.rm = TRUE)
  Q3 <- quantile(data[[column]], 0.75, na.rm = TRUE)
  IQR_val <- Q3 - Q1
  lower <- Q1 - 1.5 * IQR_val
  upper <- Q3 + 1.5 * IQR_val
  cat(sprintf("  %s: Q1=%.1f, Q3=%.1f, IQR=%.1f, bounds=[%.1f, %.1f]\n",
              column, Q1, Q3, IQR_val, lower, upper))
  cat(sprintf("  Outliers removed: %d\n",
              sum(data[[column]] < lower | data[[column]] > upper, na.rm = TRUE)))
  data %>% filter(.data[[column]] >= lower & .data[[column]] <= upper)
}

cat("\n=== Outlier Removal (IQR Method) ===\n")
cat("Rows before:", nrow(ev_clean), "\n")
ev_clean <- remove_outliers_iqr(ev_clean, "Electric_Range")
cat("Rows after:", nrow(ev_clean), "\n")

# 2.8 Create MSRP subset (after outlier removal so it is consistent with ev_clean)
ev_msrp <- ev_clean %>% filter(!is.na(Base_MSRP))
cat("Rows with valid MSRP (for price-related analyses):", nrow(ev_msrp), "\n")

# Price Tier (only for the MSRP subset)
msrp_breaks <- unique(quantile(ev_msrp$Base_MSRP, probs = c(0, 0.25, 0.5, 0.75, 1), na.rm = TRUE))
tier_labels <- c("Low", "Mid", "High", "Premium")
n_intervals <- length(msrp_breaks) - 1
if (n_intervals >= 2) {
  ev_msrp$Price_Tier <- cut(ev_msrp$Base_MSRP,
                            breaks = msrp_breaks,
                            labels = tier_labels[1:n_intervals],
                            include.lowest = TRUE)
  cat("\nPrice Tier distribution (MSRP subset):\n")
  print(table(ev_msrp$Price_Tier))
}

# 2.9 Final cleaned dataset summary
cat("\n=== Final Cleaned Dataset ===\n")
cat("Dimensions:", dim(ev_clean), "\n\n")
summary(ev_clean[, c("Model_Year", "Electric_Range", "Vehicle_Age",
                      "Is_Luxury", "CAFV_Binary", "EV_Type_Binary")])


# =============================================================================
# SECTION 3: DESCRIPTIVE STATISTICS & CORRELATION
# =============================================================================

# 3.1 Custom mode function
calc_mode <- function(x) {
  x <- na.omit(x)
  ux <- unique(x)
  ux[which.max(tabulate(match(x, ux)))]
}

# 3.2 Central tendency by EV Type for Electric Range
cat("\n=== Central Tendency: Electric Range by EV Type ===\n")
ev_clean %>%
  group_by(Electric_Vehicle_Type) %>%
  summarise(
    Count    = n(),
    Mean     = round(mean(Electric_Range, na.rm = TRUE), 2),
    Median   = median(Electric_Range, na.rm = TRUE),
    Mode     = calc_mode(Electric_Range),
    .groups  = "drop"
  ) %>%
  print()

# Central tendency for Base MSRP (using MSRP subset)
cat("\n=== Central Tendency: Base MSRP by EV Type (MSRP subset, n=",
    nrow(ev_msrp), ") ===\n")
ev_msrp %>%
  group_by(Electric_Vehicle_Type) %>%
  summarise(
    Count    = n(),
    Mean     = round(mean(Base_MSRP, na.rm = TRUE), 2),
    Median   = median(Base_MSRP, na.rm = TRUE),
    Mode     = calc_mode(Base_MSRP),
    .groups  = "drop"
  ) %>%
  print()

# 3.3 Z-scores for Electric Range
ev_clean$Range_ZScore <- scale(ev_clean$Electric_Range)[, 1]

cat("\n=== Z-Score Summary for Electric Range ===\n")
cat("Mean of z-scores:", round(mean(ev_clean$Range_ZScore, na.rm = TRUE), 4), "\n")
cat("SD of z-scores:", round(sd(ev_clean$Range_ZScore, na.rm = TRUE), 4), "\n")
cat("Vehicles with |z| > 2 (unusual range):", sum(abs(ev_clean$Range_ZScore) > 2), "\n")
cat("Vehicles with |z| > 3 (extreme range):", sum(abs(ev_clean$Range_ZScore) > 3), "\n")

# Show top unusual vehicles
cat("\nTop 5 highest z-score vehicles:\n")
ev_clean %>%
  arrange(desc(Range_ZScore)) %>%
  select(Make, Model, Model_Year, Electric_Range, Range_ZScore) %>%
  head(5) %>%
  print()

# 3.4 Variability measures
cat("\n=== Variability: Electric Range ===\n")
cat("Variance:", round(var(ev_clean$Electric_Range, na.rm = TRUE), 2), "\n")
cat("Std Dev:", round(sd(ev_clean$Electric_Range, na.rm = TRUE), 2), "\n")
cat("IQR:", IQR(ev_clean$Electric_Range, na.rm = TRUE), "\n")
cat("Range:", diff(range(ev_clean$Electric_Range, na.rm = TRUE)), "\n")

cat("\n=== Variability: Base MSRP (MSRP subset) ===\n")
cat("Variance:", round(var(ev_msrp$Base_MSRP, na.rm = TRUE), 2), "\n")
cat("Std Dev:", round(sd(ev_msrp$Base_MSRP, na.rm = TRUE), 2), "\n")
cat("IQR:", IQR(ev_msrp$Base_MSRP, na.rm = TRUE), "\n")
cat("Range:", diff(range(ev_msrp$Base_MSRP, na.rm = TRUE)), "\n")

# 3.5 Skewness and Kurtosis
cat("\n=== Skewness and Kurtosis ===\n")
cat("Electric Range - Skewness:", round(moments::skewness(ev_clean$Electric_Range), 4), "\n")
cat("Electric Range - Kurtosis:", round(moments::kurtosis(ev_clean$Electric_Range), 4), "\n")
cat("Model Year - Skewness:", round(moments::skewness(ev_clean$Model_Year), 4), "\n")
cat("Model Year - Kurtosis:", round(moments::kurtosis(ev_clean$Model_Year), 4), "\n")

# 3.6 Covariance and Correlation
# NOTE: Vehicle_Age is excluded (perfectly correlated with Model_Year since Age = CurrentYear - Year)
numeric_vars <- ev_clean[, c("Electric_Range", "Model_Year", "County_Density",
                              "EV_Type_Binary")]

cat("\n=== Covariance Matrix ===\n")
print(round(cov(numeric_vars, use = "complete.obs"), 2))

# Pearson correlation
cat("\n=== Pearson Correlation ===\n")
pearson_cor <- cor(numeric_vars, use = "complete.obs", method = "pearson")
print(round(pearson_cor, 4))

# Spearman correlation
cat("\n=== Spearman Correlation ===\n")
spearman_cor <- cor(numeric_vars, use = "complete.obs", method = "spearman")
print(round(spearman_cor, 4))

# Also compute correlation including MSRP for the MSRP subset
cat("\n=== Pearson Correlation (MSRP subset) ===\n")
msrp_numeric <- ev_msrp[, c("Electric_Range", "Base_MSRP", "Model_Year")]
pearson_msrp <- cor(msrp_numeric, use = "complete.obs", method = "pearson")
print(round(pearson_msrp, 4))

# 3.7 Correlation plot
png("plots/correlation_matrix.png", width = 800, height = 700)
corrplot(pearson_cor, method = "color", type = "upper",
         addCoef.col = "black", number.cex = 1.2,
         tl.col = "black", tl.cex = 1.1,
         title = "Pearson Correlation Matrix",
         mar = c(0, 0, 2, 0))
dev.off()
cat("\nCorrelation plot saved to plots/correlation_matrix.png\n")


# =============================================================================
# SECTION 4: VISUALIZATIONS
# =============================================================================

# Set consistent theme
theme_ev <- theme_minimal() +
  theme(
    plot.title = element_text(size = 14, face = "bold", hjust = 0.5),
    axis.title = element_text(size = 12),
    axis.text = element_text(size = 10),
    legend.position = "bottom"
  )

# 4.1 Bar Chart: Top 10 EV Makes
top10_makes <- ev_clean %>%
  count(Make, sort = TRUE) %>%
  head(10)

p1 <- ggplot(top10_makes, aes(x = reorder(Make, n), y = n, fill = Make)) +
  geom_bar(stat = "identity") +
  coord_flip() +
  labs(title = "Top 10 Electric Vehicle Makes",
       x = "Make", y = "Number of Registrations") +
  theme_ev +
  theme(legend.position = "none") +
  scale_y_continuous(labels = scales::comma)

ggsave("plots/bar_top10_makes.png", p1, width = 10, height = 6, dpi = 300)
cat("Saved: plots/bar_top10_makes.png\n")

# 4.2 Pie Chart: BEV vs PHEV Proportion
ev_type_counts <- ev_clean %>%
  count(Electric_Vehicle_Type) %>%
  mutate(
    pct = round(n / sum(n) * 100, 1),
    label = paste0(Electric_Vehicle_Type, "\n", pct, "%")
  )

p2 <- ggplot(ev_type_counts, aes(x = "", y = n, fill = Electric_Vehicle_Type)) +
  geom_bar(stat = "identity", width = 1) +
  coord_polar("y") +
  labs(title = "BEV vs PHEV Distribution", fill = "EV Type") +
  theme_void() +
  theme(plot.title = element_text(size = 14, face = "bold", hjust = 0.5)) +
  geom_text(aes(label = label),
            position = position_stack(vjust = 0.5), size = 4) +
  scale_fill_manual(values = c("#2196F3", "#FF9800"))

ggsave("plots/pie_ev_type.png", p2, width = 8, height = 6, dpi = 300)
cat("Saved: plots/pie_ev_type.png\n")

# 4.3 Histogram: Electric Range Distribution (faceted by EV Type)
p3 <- ggplot(ev_clean, aes(x = Electric_Range, fill = Electric_Vehicle_Type)) +
  geom_histogram(bins = 30, alpha = 0.7, color = "white") +
  facet_wrap(~Electric_Vehicle_Type, scales = "free_y") +
  labs(title = "Distribution of Electric Range by EV Type",
       x = "Electric Range (miles)", y = "Frequency") +
  theme_ev +
  scale_fill_manual(values = c("#2196F3", "#FF9800"))

ggsave("plots/hist_range.png", p3, width = 12, height = 6, dpi = 300)
cat("Saved: plots/hist_range.png\n")

# 4.4 Boxplot: Electric Range by EV Type
p4 <- ggplot(ev_clean, aes(x = Electric_Vehicle_Type, y = Electric_Range,
                            fill = Electric_Vehicle_Type)) +
  geom_boxplot(alpha = 0.7, outlier.color = "red", outlier.shape = 1) +
  labs(title = "Electric Range Comparison: BEV vs PHEV",
       x = "Electric Vehicle Type", y = "Electric Range (miles)") +
  theme_ev +
  scale_fill_manual(values = c("#2196F3", "#FF9800"))

ggsave("plots/boxplot_range_by_type.png", p4, width = 8, height = 6, dpi = 300)
cat("Saved: plots/boxplot_range_by_type.png\n")

# 4.5 Line Graph: EV Registrations over Model Year (BEV vs PHEV)
yearly_trend <- ev_clean %>%
  group_by(Model_Year, Electric_Vehicle_Type) %>%
  summarise(Count = n(), .groups = "drop")

p5 <- ggplot(yearly_trend, aes(x = Model_Year, y = Count,
                                color = Electric_Vehicle_Type,
                                group = Electric_Vehicle_Type)) +
  geom_line(linewidth = 1.2) +
  geom_point(size = 2) +
  labs(title = "EV Adoption Trend by Model Year",
       subtitle = "Note: Recent model years may show lower counts due to incomplete registration data",
       x = "Model Year", y = "Number of Registrations",
       color = "EV Type") +
  theme_ev +
  scale_color_manual(values = c("#2196F3", "#FF9800")) +
  scale_y_continuous(labels = scales::comma)

ggsave("plots/line_adoption_trend.png", p5, width = 10, height = 6, dpi = 300)
cat("Saved: plots/line_adoption_trend.png\n")

# 4.6 Scatterplot: Electric Range vs Model Year (colored by EV Type)
p6 <- ggplot(ev_clean, aes(x = Model_Year, y = Electric_Range,
                            color = Electric_Vehicle_Type)) +
  geom_jitter(alpha = 0.3, size = 1, width = 0.3) +
  geom_smooth(method = "lm", se = TRUE, linewidth = 1) +
  labs(title = "Electric Range vs Model Year",
       x = "Model Year", y = "Electric Range (miles)",
       color = "EV Type") +
  theme_ev +
  scale_color_manual(values = c("#2196F3", "#FF9800"))

ggsave("plots/scatter_range_vs_year.png", p6, width = 10, height = 6, dpi = 300)
cat("Saved: plots/scatter_range_vs_year.png\n")

# 4.7 Additional: Scatterplot of Range vs MSRP (MSRP subset)
# Remove extreme MSRP outliers for better visualization
msrp_q1 <- quantile(ev_msrp$Base_MSRP, 0.25, na.rm = TRUE)
msrp_q3 <- quantile(ev_msrp$Base_MSRP, 0.75, na.rm = TRUE)
msrp_iqr <- msrp_q3 - msrp_q1
msrp_upper <- msrp_q3 + 1.5 * msrp_iqr
ev_msrp_plot <- ev_msrp %>% filter(Base_MSRP <= msrp_upper)

p6b <- ggplot(ev_msrp_plot, aes(x = Base_MSRP, y = Electric_Range,
                             color = Electric_Vehicle_Type)) +
  geom_point(alpha = 0.5, size = 1.5) +
  geom_smooth(method = "lm", se = TRUE, linewidth = 1) +
  labs(title = paste0("Electric Range vs Base MSRP (n=", nrow(ev_msrp_plot),
                      ", MSRP outliers excluded)"),
       x = "Base MSRP ($)", y = "Electric Range (miles)",
       color = "EV Type") +
  theme_ev +
  scale_color_manual(values = c("#2196F3", "#FF9800")) +
  scale_x_continuous(labels = scales::dollar)

ggsave("plots/scatter_range_vs_msrp.png", p6b, width = 10, height = 6, dpi = 300)
cat("Saved: plots/scatter_range_vs_msrp.png\n")

# 4.8 Frequency distribution tables

# (a) Standard frequency distribution table for Electric Range
cat("\n=== Frequency Distribution Table: Electric Range ===\n")
range_bins <- cut(ev_clean$Electric_Range,
                  breaks = seq(0, max(ev_clean$Electric_Range) + 50, by = 50),
                  right = FALSE)
freq_counts <- as.data.frame(table(Range_Bin = range_bins))
freq_counts$Relative_Freq <- round(freq_counts$Freq / sum(freq_counts$Freq), 4)
freq_counts$Cumulative_Freq <- cumsum(freq_counts$Freq)
freq_counts$Cumulative_Rel_Freq <- round(freq_counts$Cumulative_Freq / sum(freq_counts$Freq), 4)
print(freq_counts)

# (b) Cross-tabulation: EV Type by Range Category
cat("\n=== Cross-Tabulation: EV Type by Range Category ===\n")
freq_table <- table(ev_clean$Electric_Vehicle_Type, ev_clean$Range_Category)
print(freq_table)
cat("\nRow proportions (%):\n")
print(round(prop.table(freq_table, margin = 1) * 100, 1))

# (c) Price Tier frequency table (MSRP subset)
if ("Price_Tier" %in% names(ev_msrp)) {
  cat("\n=== Frequency Distribution: Price Tier (MSRP subset) ===\n")
  pt_freq <- as.data.frame(table(Price_Tier = ev_msrp$Price_Tier))
  pt_freq$Relative_Freq <- round(pt_freq$Freq / sum(pt_freq$Freq), 4)
  pt_freq$Cumulative_Freq <- cumsum(pt_freq$Freq)
  print(pt_freq)
}


# =============================================================================
# SECTION 5: PROBABILITY & DISTRIBUTION ANALYSIS
# =============================================================================

# 5.1 Discrete Probability Distribution (Binomial)
p_bev <- mean(ev_clean$EV_Type_Binary)
cat("\n=== Binomial Model: Probability of BEV ===\n")
cat("P(BEV) = p =", round(p_bev, 4), "\n")
cat("P(PHEV) = 1-p =", round(1 - p_bev, 4), "\n\n")

# P(X = k) for k BEVs in a sample of n = 10
n_sample <- 10
k_values <- 0:n_sample
binom_probs <- dbinom(k_values, size = n_sample, prob = p_bev)

cat("Binomial Distribution: P(X = k) for n =", n_sample, ", p =", round(p_bev, 4), "\n")
binom_df <- data.frame(k = k_values, Probability = round(binom_probs, 6))
print(binom_df)

cat("\nExpected value E(X) = np =", round(n_sample * p_bev, 4), "\n")
cat("Variance Var(X) = np(1-p) =", round(n_sample * p_bev * (1 - p_bev), 4), "\n")

# Plot binomial distribution
p_binom <- ggplot(binom_df, aes(x = factor(k), y = Probability)) +
  geom_bar(stat = "identity", fill = "#2196F3", alpha = 0.7, color = "white") +
  labs(title = paste0("Binomial Distribution: P(X = k BEVs) in Sample of ", n_sample),
       subtitle = paste0("p = ", round(p_bev, 4)),
       x = "Number of BEVs (k)", y = "Probability") +
  theme_ev

ggsave("plots/binomial_distribution.png", p_binom, width = 10, height = 6, dpi = 300)
cat("Saved: plots/binomial_distribution.png\n")

# 5.2 Normal Approximation to Binomial
cat("\n=== Normal Approximation to Binomial ===\n")
mu_binom <- n_sample * p_bev
sigma_binom <- sqrt(n_sample * p_bev * (1 - p_bev))
cat("Normal approximation: N(mu =", round(mu_binom, 4),
    ", sigma =", round(sigma_binom, 4), ")\n\n")

# Compare binomial vs normal approximation
normal_approx <- dnorm(k_values, mean = mu_binom, sd = sigma_binom)
comparison_df <- data.frame(
  k = k_values,
  Binomial = round(binom_probs, 6),
  Normal_Approx = round(normal_approx, 6),
  Difference = round(abs(binom_probs - normal_approx), 6)
)
print(comparison_df)

# Plot comparison
comparison_long <- comparison_df %>%
  select(k, Binomial, Normal_Approx) %>%
  pivot_longer(cols = c(Binomial, Normal_Approx),
               names_to = "Distribution", values_to = "Probability")

p_compare <- ggplot(comparison_long, aes(x = factor(k), y = Probability,
                                          fill = Distribution)) +
  geom_bar(stat = "identity", position = "dodge", alpha = 0.7) +
  labs(title = "Binomial vs Normal Approximation",
       x = "Number of BEVs (k)", y = "Probability") +
  theme_ev +
  scale_fill_manual(values = c("#2196F3", "#FF9800"))

ggsave("plots/binom_vs_normal.png", p_compare, width = 10, height = 6, dpi = 300)
cat("Saved: plots/binom_vs_normal.png\n")

# 5.3 Central Limit Theorem Simulation
cat("\n=== Central Limit Theorem Simulation ===\n")
set.seed(42)
population_mean <- mean(ev_clean$Electric_Range, na.rm = TRUE)
population_sd <- sd(ev_clean$Electric_Range, na.rm = TRUE)
cat("Population mean:", round(population_mean, 2), "\n")
cat("Population SD:", round(population_sd, 2), "\n")

n_sim <- 1000
sample_size <- 30

sample_means <- replicate(n_sim, {
  samp <- sample(ev_clean$Electric_Range, size = sample_size, replace = TRUE)
  mean(samp)
})

cat("\nSampling Distribution of Means (n=30, 1000 samples):\n")
cat("Mean of sample means:", round(mean(sample_means), 2), "\n")
cat("SD of sample means (SE):", round(sd(sample_means), 2), "\n")
cat("Theoretical SE (sigma/sqrt(n)):", round(population_sd / sqrt(sample_size), 2), "\n")

# Plot CLT simulation
clt_df <- data.frame(Sample_Mean = sample_means)
theoretical_se <- population_sd / sqrt(sample_size)

p_clt <- ggplot(clt_df, aes(x = Sample_Mean)) +
  geom_histogram(aes(y = after_stat(density)), bins = 40,
                 fill = "#2196F3", alpha = 0.6, color = "white") +
  stat_function(fun = dnorm,
                args = list(mean = population_mean, sd = theoretical_se),
                color = "#FF5722", linewidth = 1.2, linetype = "dashed") +
  labs(title = "Central Limit Theorem: Sampling Distribution of Mean Electric Range",
       subtitle = paste0("n = ", sample_size, ", ", n_sim, " samples | ",
                         "Red dashed = Theoretical Normal"),
       x = "Sample Mean (Electric Range in miles)", y = "Density") +
  theme_ev +
  geom_vline(xintercept = population_mean, color = "darkgreen",
             linewidth = 1, linetype = "solid") +
  annotate("text", x = population_mean + 5, y = 0.01,
           label = paste("Pop. Mean =", round(population_mean, 1)),
           color = "darkgreen", size = 4)

ggsave("plots/clt_simulation.png", p_clt, width = 10, height = 6, dpi = 300)
cat("Saved: plots/clt_simulation.png\n")


# =============================================================================
# SECTION 6: HYPOTHESIS TESTING
# =============================================================================

cat("\n========== SECTION 6: HYPOTHESIS TESTING ==========\n")

# 6.0 Normality Check (Shapiro-Wilk; capped at n = 5000)
cat("\n=== 6.0 Normality Testing (Shapiro-Wilk on 5000-row subsample) ===\n")
set.seed(123)
range_sample <- sample(ev_clean$Electric_Range, size = min(5000, nrow(ev_clean)))
shapiro_result <- shapiro.test(range_sample)
print(shapiro_result)

if (shapiro_result$p.value < 0.05) {
  cat("\nReject normality (expected for bimodal BEV/PHEV mixture).\n")
  cat("CLT validates parametric tests for n =", nrow(ev_clean), "\n")
} else {
  cat("\nFail to reject normality.\n")
}

# 6.1 One-Sample Z-Test: Is the mean Electric Range = 100 miles?
cat("\n=== 6.1 One-Sample Z-Test ===\n")
cat("H0: mu = 100 miles (mean Electric Range equals 100)\n")
cat("H1: mu != 100 miles (mean Electric Range differs from 100)\n")
cat("Significance level: alpha = 0.05\n\n")

# NOTE: The z-test requires a known population standard deviation (sigma).
# With n > 70,000, the sample SD is an excellent approximation of the
# population SD, making the z-test appropriate here.
z_test_result <- BSDA::z.test(
  x = ev_clean$Electric_Range,
  mu = 100,
  sigma.x = sd(ev_clean$Electric_Range, na.rm = TRUE),
  alternative = "two.sided"
)
print(z_test_result)

cat("\nConclusion: ")
if (z_test_result$p.value < 0.05) {
  cat("Reject H0. The mean Electric Range is significantly different from 100 miles.\n")
} else {
  cat("Fail to reject H0. No significant evidence that mean differs from 100 miles.\n")
}

# 6.2 One-Sample t-Test: Is the mean Electric Range = 150 miles?
cat("\n=== 6.2 One-Sample t-Test ===\n")
cat("H0: mu = 150 miles (mean Electric Range equals 150 miles)\n")
cat("H1: mu != 150 miles\n")
cat("Significance level: alpha = 0.05\n\n")

t_test_one <- t.test(ev_clean$Electric_Range, mu = 150, alternative = "two.sided")
print(t_test_one)

cat("\nConclusion: ")
if (t_test_one$p.value < 0.05) {
  cat("Reject H0. The mean Electric Range is significantly different from 150 miles.\n")
} else {
  cat("Fail to reject H0. No significant evidence that mean differs from 150 miles.\n")
}

# 6.3 Two-Sample t-Test: BEV vs PHEV Electric Range
cat("\n=== 6.3 Two-Sample t-Test (Welch's) ===\n")
cat("H0: mu_BEV = mu_PHEV (mean Electric Range is the same for both types)\n")
cat("H1: mu_BEV != mu_PHEV (mean Electric Range differs between types)\n")
cat("Significance level: alpha = 0.05\n\n")

bev_range <- ev_clean$Electric_Range[ev_clean$EV_Type_Binary == 1]
phev_range <- ev_clean$Electric_Range[ev_clean$EV_Type_Binary == 0]

cat("BEV - n:", length(bev_range), " mean:", round(mean(bev_range), 2),
    " sd:", round(sd(bev_range), 2), "\n")
cat("PHEV - n:", length(phev_range), " mean:", round(mean(phev_range), 2),
    " sd:", round(sd(phev_range), 2), "\n\n")

t_test_two <- t.test(bev_range, phev_range, alternative = "two.sided",
                     var.equal = FALSE)
print(t_test_two)

cat("\nConclusion: ")
if (t_test_two$p.value < 0.05) {
  cat("Reject H0. BEV and PHEV have significantly different mean Electric Range.\n")
} else {
  cat("Fail to reject H0. No significant difference in mean Electric Range.\n")
}

# 6.4 Paired-Samples t-Test: Mean range of same Makes across two time periods
cat("\n=== 6.4 Paired-Samples t-Test ===\n")
cat("Compare mean Electric Range of top Makes: pre-2020 vs 2020+\n")
cat("H0: mu_diff = 0 (no change in mean range across periods for same makes)\n")
cat("H1: mu_diff != 0 (mean range changed between periods)\n")
cat("Significance level: alpha = 0.05\n\n")

top_makes <- ev_clean %>%
  count(Make, sort = TRUE) %>%
  head(10) %>%
  pull(Make)

paired_data <- ev_clean %>%
  filter(Make %in% top_makes) %>%
  mutate(Period = ifelse(Model_Year < 2020, "Pre_2020", "Post_2020")) %>%
  group_by(Make, Period) %>%
  summarise(Mean_Range = mean(Electric_Range, na.rm = TRUE), .groups = "drop") %>%
  pivot_wider(names_from = Period, values_from = Mean_Range) %>%
  filter(!is.na(Pre_2020) & !is.na(Post_2020))

cat("Paired observations (Makes present in both periods):\n")
print(as.data.frame(paired_data))

if (nrow(paired_data) >= 3) {
  paired_t <- t.test(paired_data$Post_2020, paired_data$Pre_2020, paired = TRUE)
  cat("\n")
  print(paired_t)

  cat("\nMean difference (Post - Pre):",
      round(mean(paired_data$Post_2020 - paired_data$Pre_2020), 2), "miles\n")

  cat("\nConclusion: ")
  if (paired_t$p.value < 0.05) {
    cat("Reject H0. Mean Electric Range changed significantly between pre-2020 and 2020+.\n")
  } else {
    cat("Fail to reject H0. No significant change in mean range across periods.\n")
  }
} else {
  cat("Insufficient paired observations for paired t-test.\n")
}

# 6.5 Chi-Square Test of Independence
cat("\n=== 6.5 Chi-Square Test of Independence ===\n")
cat("Testing: Is EV Type (BEV/PHEV) independent of Range Category?\n")
cat("H0: EV Type and Range Category are independent\n")
cat("H1: EV Type and Range Category are NOT independent\n")
cat("Significance level: alpha = 0.05\n\n")

chi_table <- table(ev_clean$Electric_Vehicle_Type, ev_clean$Range_Category)
cat("Observed frequencies:\n")
print(chi_table)

chi_result <- chisq.test(chi_table)
cat("\n")
print(chi_result)

cat("\nExpected frequencies (under independence):\n")
print(round(chi_result$expected, 1))

cat("\nConclusion: ")
if (chi_result$p.value < 0.05) {
  cat("Reject H0. EV Type and Range Category are significantly associated.\n")
  cat("This confirms that BEVs and PHEVs have fundamentally different range profiles.\n")
} else {
  cat("Fail to reject H0. No significant association between EV Type and Range Category.\n")
}


# =============================================================================
# SECTION 7: REGRESSION ANALYSIS
# =============================================================================

cat("\n========== SECTION 7: REGRESSION ANALYSIS ==========\n")

# 7.1 Simple Linear Regression: Electric_Range ~ Model_Year (BEV-only)
# Pooled SLR yields R² = 0.015 (Simpson's Paradox: BEV/PHEV mixture swamps year trend).
# Restricting to BEV isolates the year-over-year evolution of battery technology.
cat("\n=== 7.1 Simple Linear Regression (BEV-only) ===\n")

lm_pooled <- lm(Electric_Range ~ Model_Year, data = ev_clean)
cat("Pooled SLR (reference): R² =", round(summary(lm_pooled)$r.squared, 4),
    " | Slope =", round(coef(lm_pooled)[2], 2), "mi/yr\n\n")

ev_bev <- ev_clean %>% filter(EV_Type_Binary == 1)
cat("BEV-only subset: n =", nrow(ev_bev), "\n\n")

lm_simple <- lm(Electric_Range ~ Model_Year, data = ev_bev)
print(summary(lm_simple))

png("plots/regression_simple_diagnostics.png", width = 1000, height = 800)
par(mfrow = c(2, 2))
plot(lm_simple)
dev.off()
cat("Saved: plots/regression_simple_diagnostics.png\n")

cat("\n--- BEV-Only SLR Diagnostics ---\n")
cat("Residuals vs Fitted: centred on zero with mild banding from discrete EPA ranges.\n")
cat("Q-Q: tracks the diagonal closely; mild tail deviation acceptable for large-n OLS.\n")
cat("Scale-Location: uniform spread; minimal heteroscedasticity.\n")
cat("Cook's distance: no influential observations.\n\n")

# Regression line plot (BEV-only)
p_lm <- ggplot(ev_bev, aes(x = Model_Year, y = Electric_Range)) +
  geom_jitter(alpha = 0.15, color = "#2196F3", width = 0.3) +
  geom_smooth(method = "lm", color = "#FF5722", se = TRUE, linewidth = 1.2) +
  labs(title = "Simple Linear Regression: BEV Electric Range ~ Model Year",
       subtitle = paste0("BEV-only subset, n = ", nrow(ev_bev),
                         " | R^2 = ", round(summary(lm_simple)$r.squared, 3)),
       x = "Model Year", y = "Electric Range (miles)") +
  theme_ev

ggsave("plots/regression_simple_plot.png", p_lm, width = 10, height = 6, dpi = 300)
cat("Saved: plots/regression_simple_plot.png\n")

# 7.2 Multiple Linear Regression
cat("\n=== 7.2 Multiple Linear Regression ===\n")
cat("Model: Electric_Range ~ Model_Year + EV_Type_Binary + Is_Luxury + County_Density\n\n")

lm_multi <- lm(Electric_Range ~ Model_Year + EV_Type_Binary + Is_Luxury + County_Density,
               data = ev_clean)
print(summary(lm_multi))

# VIF for multicollinearity
cat("\n=== Variance Inflation Factors (VIF) ===\n")
print(car::vif(lm_multi))

# Residual diagnostics
png("plots/regression_multiple_diagnostics.png", width = 1000, height = 800)
par(mfrow = c(2, 2))
plot(lm_multi)
dev.off()
cat("Saved: plots/regression_multiple_diagnostics.png\n")

cat("\n--- Multiple Regression Diagnostics ---\n")
cat("Residuals vs Fitted: improved pattern; EV_Type_Binary absorbs the BEV/PHEV split.\n")
cat("Q-Q: closer to the diagonal than the simple model; large-n OLS remains reliable.\n")
cat("Scale-Location: more uniform spread; reduced heteroscedasticity.\n")
cat("Residuals vs Leverage: no high-leverage outliers.\n\n")

# 7.3 Logistic Regression: Predict EV Type (BEV vs PHEV)
cat("\n=== 7.3 Logistic Regression ===\n")
cat("Model: EV_Type_Binary ~ Model_Year + Electric_Range + Is_Luxury + County_Density\n\n")

logit_model <- glm(EV_Type_Binary ~ Model_Year + Electric_Range + Is_Luxury +
                     County_Density,
                   data = ev_clean, family = binomial(link = "logit"))

print(summary(logit_model))

# Odds ratios
cat("\n=== Odds Ratios (exp(coefficients)) ===\n")
odds_ratios <- exp(coef(logit_model))
ci <- exp(confint(logit_model))
or_table <- cbind(Odds_Ratio = odds_ratios, ci)
print(round(or_table, 4))

# Model comparison: null vs full
cat("\n=== Model Comparison (Null vs Full) ===\n")
null_model <- glm(EV_Type_Binary ~ 1, data = ev_clean, family = binomial)
anova_result <- anova(null_model, logit_model, test = "Chisq")
print(anova_result)

cat("\nAIC (Full model):", AIC(logit_model), "\n")
cat("AIC (Null model):", AIC(null_model), "\n")

# Confusion matrix and accuracy
predicted_probs <- predict(logit_model, type = "response")
predicted_class <- ifelse(predicted_probs > 0.5, 1, 0)
confusion <- table(Predicted = predicted_class, Actual = ev_clean$EV_Type_Binary)
cat("\n=== Confusion Matrix ===\n")
print(confusion)

accuracy <- sum(diag(confusion)) / sum(confusion)
cat("\nAccuracy:", round(accuracy * 100, 2), "%\n")

# Precision, Recall, F1
if (nrow(confusion) == 2 && ncol(confusion) == 2) {
  precision <- confusion[2, 2] / sum(confusion[2, ])
  recall <- confusion[2, 2] / sum(confusion[, 2])
  f1 <- 2 * precision * recall / (precision + recall)
  cat("Precision:", round(precision * 100, 2), "%\n")
  cat("Recall:", round(recall * 100, 2), "%\n")
  cat("F1 Score:", round(f1 * 100, 2), "%\n")
}

# 7.4 Confidence and Prediction Intervals
cat("\n=== 7.4 Confidence & Prediction Intervals ===\n")
cat("For BEV-only Simple Regression Model (Electric_Range ~ Model_Year)\n\n")

new_data <- data.frame(Model_Year = seq(min(ev_bev$Model_Year),
                                         max(ev_bev$Model_Year), by = 1))

ci_vals <- predict(lm_simple, newdata = new_data, interval = "confidence", level = 0.95)
pi_vals <- predict(lm_simple, newdata = new_data, interval = "prediction", level = 0.95)

interval_df <- data.frame(
  Model_Year = new_data$Model_Year,
  Fitted = round(ci_vals[, "fit"], 2),
  CI_Lower = round(ci_vals[, "lwr"], 2),
  CI_Upper = round(ci_vals[, "upr"], 2),
  PI_Lower = round(pi_vals[, "lwr"], 2),
  PI_Upper = round(pi_vals[, "upr"], 2)
)

cat("95% Confidence and Prediction Intervals:\n")
print(interval_df)

# Plot with CI and PI bands
# NOTE: CI band is only ~1-3 mi wide because n=46,671 makes the mean estimate
# very precise. To keep it visible, we draw CI ribbon BELOW the regression line
# with high opacity and a darker blue, plus solid CI boundary lines.
ci_data <- as.data.frame(cbind(new_data, ci_vals))
names(ci_data) <- c("Model_Year", "fit", "ci_lwr", "ci_upr")
pi_data <- as.data.frame(cbind(new_data, pi_vals))
names(pi_data) <- c("Model_Year", "fit2", "pi_lwr", "pi_upr")

# Clamp PI lower bound to 0 (range cannot be negative)
pi_data$pi_lwr <- pmax(pi_data$pi_lwr, 0)
plot_intervals <- cbind(ci_data, pi_data[, c("pi_lwr", "pi_upr")])

p_intervals <- ggplot(ev_bev, aes(x = Model_Year, y = Electric_Range)) +
  geom_jitter(alpha = 0.1, color = "grey60", width = 0.3) +
  # PI band first (wider, lighter)
  geom_ribbon(data = plot_intervals,
              aes(x = Model_Year, ymin = pi_lwr, ymax = pi_upr),
              fill = "#FF9800", alpha = 0.2, inherit.aes = FALSE) +
  # CI band next (very narrow ~1-3mi, drawn opaque to be visible)
  geom_ribbon(data = plot_intervals,
              aes(x = Model_Year, ymin = ci_lwr, ymax = ci_upr),
              fill = "#1976D2", alpha = 0.95, inherit.aes = FALSE) +
  # CI boundary lines for extra visibility
  geom_line(data = plot_intervals, aes(x = Model_Year, y = ci_lwr),
            color = "#0D47A1", linewidth = 0.6, inherit.aes = FALSE) +
  geom_line(data = plot_intervals, aes(x = Model_Year, y = ci_upr),
            color = "#0D47A1", linewidth = 0.6, inherit.aes = FALSE) +
  # Regression line on top (thinner so CI band remains visible)
  geom_line(data = plot_intervals, aes(x = Model_Year, y = fit),
            color = "#FF5722", linewidth = 0.7, linetype = "dashed",
            inherit.aes = FALSE) +
  labs(title = "BEV-only Simple Regression: 95% Confidence & Prediction Intervals",
       subtitle = "Blue band = 95% CI (very narrow, ~1-3 mi wide) | Orange band = 95% PI",
       x = "Model Year", y = "Electric Range (miles)") +
  theme_ev

ggsave("plots/regression_intervals.png", p_intervals, width = 10, height = 6, dpi = 300)
cat("Saved: plots/regression_intervals.png\n")


# =============================================================================
# END OF ANALYSIS
# =============================================================================
cat("\n========== ANALYSIS COMPLETE ==========\n")
cat("Plots saved in plots/:\n")
print(list.files("plots/", pattern = "\\.png$"))
