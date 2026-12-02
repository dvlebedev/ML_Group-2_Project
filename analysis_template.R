# Load packages
library(tidyverse)
library(tidymodels)

# Denis can edit this

# You may need to install this package:
# install.packages("timetk")
library(timetk)

# Load customer data
load('customers.RData')

# Configure parallel processing
# You may need to install this package:
# install.packages("future")
future::plan(future::multisession(
  workers = max(1, parallel::detectCores() - 1)))

# Colorblind-safe palette:
pal <- c("#E69F00", "#56B4E9", "#009E73", 
         "#0072B2", "#D55E00", "#CC79A7", "#F0E442")

# Set the seed for reproducibility
set.seed(101)


##########################################################################
# Split the data:
# * The analysis set contains observations from 2025 and earlier.
# * The assessment set contains observations from 2026.

# About 80% of the data is in the analysis set:
prop_analysis <- summarise(customers, p = sum(year < 2026)/n())$p
prop_analysis

# `initial_time_split()` splits rows in their existing order. Because
# `customers` is sorted by year, this creates the required temporal split.
split <- initial_time_split(customers, prop = prop_analysis)
analysis_set <- training(split)

# Create rolling time-series cross-validation folds. Within each fold, the
# training portion contains earlier years and the validation portion contains
# the next year. The training window expands across calendar time. The first
# chronological fold uses four complete years for the training portion.
folds <- time_series_cv(
  data        = analysis_set,
  date_var    = .resample_date,
  initial     = "4 years",
  assess      = "1 year",
  skip        = "1 year",
  cumulative  = TRUE
)

# Display the resampling plan. `time_series_cv()` returns the most recent fold
# first, so fold numbers do not follow chronological order.
folds |>
  tk_time_series_cv_plan() |> 
  summarise(a = min(year), b = max(year), .by = c(.id, .key)) |> 
  transmute(fold = .id, role = .key, 
            date_range = case_when(a == b ~as.character(a),
                                   TRUE ~ str_glue("{a}-{b}"))) |> 
  arrange(desc(fold), role) |> 
  pivot_wider(names_from = role, values_from = date_range) |> 
  rename(validation = testing)

##########################################################################
# DATA PREPARATION
# We only look at the analysis set (2016-2025) here. The 2026 outcomes are
# not used until the final model is chosen, otherwise our choices could be
# influenced by the 2026 data (data leakage).

# The template only creates the analysis set, so here i saved the 2026
# assessment set for later use.
assessment_set <- testing(split)

# Check that the split worked: analysis is 2016-2025, assessment is 2026
analysis_set |> summarise(first_year = min(year), last_year = max(year), n = n())
assessment_set |> summarise(first_year = min(year), last_year = max(year), n = n())

# Overview of the variables
analysis_set |> glimpse()
analysis_set |> skimr::skim()

# 1. Outcome
# "churned" has to be the first level, because the yardstick package uses
# the first level as the positive class. This is already the case.
levels(analysis_set$churn)

# About 30% of customers churn, so the classes are somewhat imbalanced.
# A common fix is downsampling, but we decided not to use it: downsampling
# makes the model overestimate churn probabilities. That is a problem in this assignment,
# because the retention plan uses these probabilities directly to calculate
# the expected value of contacting a customer (EV = m * p * 0.3 - 5000).
analysis_set |>
  count(churn) |>
  mutate(prop = n / sum(n))

# 2. Missing values
# The only variable with missing values is value_if_retained, which is
# expected: it only exists for 2026 and is not used as a predictor anyway.
analysis_set |>
  summarise(across(everything(), ~ sum(is.na(.x)))) |>
  pivot_longer(everything(), names_to = "variable", values_to = "n_missing") |>
  filter(n_missing > 0)

# Same check for the 2026 predictors (without looking at churn)
assessment_set |>
  select(-churn) |>
  summarise(across(everything(), ~ sum(is.na(.x)))) |>
  pivot_longer(everything(), names_to = "variable", values_to = "n_missing") |>
  filter(n_missing > 0)

# 3. Customers over time
# Each customer has one row per year until they churn. This checks that
# there are no gaps between years and that "churned" only shows up in a
# customer's last year. Both are true.
analysis_set |>
  group_by(id) |>
  summarise(no_gaps         = all(diff(year) == 1),
            churn_only_last = all(churn[-n()] == "renewed")) |>
  summarise(all_no_gaps = all(no_gaps),
            all_churn_only_last = all(churn_only_last))

# The number of customers grows every year, so the later CV folds are based
# on more data than the early ones.
analysis_set |> count(year)

# 4. Overlapping variables
# tenure can be calculated exactly from year and year_acquired
# (tenure = year - year_acquired + 1). With all three in a logistic
# regression, one of them cannot be estimated. That is why tenure gets an NA
# coefficient in the baseline model (see the coefficients at the end of the
# logistic regression part).
analysis_set |>
  summarise(tenure_is_exact = all(tenure == year - year_acquired + 1))

# prev_spend is 0 for exactly the customers in their first year, so it also
# tells the model whether someone is a new customer.
analysis_set |>
  count(tenure == 1, prev_spend == 0)

# 5. Variable types
# size is an ordered factor (Small, Medium, Large). step_dummy() turns it
# into a linear and a quadratic term (size_1 and size_2) instead of normal
# 0/1 dummies, which is why those names show up in the baseline output.
class(analysis_set$size)

# The numeric variables are on very different scales (spend in euros, X_
# around 0). This does not matter for the baseline or for tree models such
# as random forests, so no normalization is needed.
analysis_set |>
  select(co_age, spend, prev_spend, tenure, X_1, X_2) |>
  summarise(across(everything(), sd))

###################################################################
#EDA (1-6)
#EDA is used to understand the data and for the presentation. 

# 1. Churn Rate per year
# The first years have few customers and more churn. From 2018 onwards the
# churn rate stays roughly between 29% and 36%.
churn_by_year <-
  analysis_set |>
  group_by(year) |>
  summarise(n = n(), churn_rate = mean(churn == "churned"))
churn_by_year

ggplot(churn_by_year, aes(x = year, y = churn_rate)) +
  geom_line(colour = pal[2]) +
  geom_point(aes(size = n), colour = pal[2]) +
  scale_x_continuous(breaks = 2016:2025) +
  scale_y_continuous(limits = c(0, 0.5)) +
  labs(x = "Contract year", y = "Churn rate", size = "Customers",
       title = "Churn rate per contract year (analysis set)") +
  theme_bw()

# 2. Churn rate per tenure
# Customers in their first year churn a lot more (about 40%) than customers
# who have been around longer: about 26% in year 2 and roughly 18-22% from
# year 3 onwards. From tenure 8 onwards the groups are very small (n = 40,
# 16 and 5), so those churn rates are a bit unreliable. The 0% at tenure 9 is
# based on only 16 customers.
churn_by_tenure <-
  analysis_set |>
  group_by(tenure) |>
  summarise(n = n(), churn_rate = mean(churn == "churned"))
churn_by_tenure

ggplot(churn_by_tenure, aes(x = factor(tenure), y = churn_rate)) +
  geom_col(fill = pal[1]) +
  geom_text(aes(label = str_c("n=", n)), vjust = -0.4, size = 3) +
  labs(x = "Tenure (years as customer)", y = "Churn rate",
       title = "Churn rate by tenure") +
  theme_bw()

# 3. Categorical variables
# Sector B and C churn more than sector A, region W churns less than the other
# regions, and large companies churn the most. The referred and premium groups
# are small, so we should not read too much into those differences.
churn_by_category <-
  analysis_set |>
  select(churn, sector, referred, premium, region, size) |>
  mutate(across(-churn, as.character)) |>
  pivot_longer(-churn, names_to = "variable", values_to = "level") |>
  group_by(variable, level) |>
  summarise(n = n(), churn_rate = mean(churn == "churned"), .groups = "drop")
churn_by_category

ggplot(churn_by_category, aes(x = level, y = churn_rate)) +
  geom_col(fill = pal[4]) +
  geom_hline(yintercept = mean(analysis_set$churn == "churned"),
             linetype = "dashed") +
  geom_text(aes(label = str_c("n=", n)), vjust = -0.4, size = 3) +
  facet_wrap(~variable, scales = "free_x") +
  scale_y_continuous(limits = c(0, 0.55)) +
  labs(x = NULL, y = "Churn rate",
       title = "Churn rate by categorical predictor",
       subtitle = "Dashed line: overall churn rate in the analysis set") +
  theme_bw()

# 4. Spend and company age
# Churners usually have lower spend and prev_spend. Spend is very skewed, so
# we plot it on a log scale. New customers are left out of the prev_spend
# plot because their prev_spend is 0.
#spend
analysis_set |>
  select(churn, spend, prev_spend) |>
  pivot_longer(-churn) |>
  filter(value > 0) |>
  ggplot(aes(x = value, fill = churn)) +
  geom_density(alpha = 0.5) +
  facet_wrap(~name) +
  scale_x_log10() +
  scale_fill_manual(values = pal) +
  labs(x = "EUR (log scale)", y = "Density",
       title = "Contracted revenue by churn status",
       subtitle = "prev_spend excludes first-year customers (prev_spend = 0)") +
  theme_bw()
#company age by churn status
ggplot(analysis_set, aes(x = churn, y = co_age, fill = churn)) +
  geom_boxplot(alpha = 0.5) +
  scale_fill_manual(values = pal) +
  labs(x = NULL, y = "Company age (years)",
       title = "Company age by churn status") +
  theme_bw() +
  theme(legend.position = "none")

# 5. How does each variable rank churners on its own?
# ROC AUC per numeric variable. An AUC below 0.5 means that higher values go
# together with less churn, so we also show the AUC the other way around.
# spend, prev_spend and tenure come out on top; every X_ variable on its own
# stays below 0.55.
univariate_auc <-
  analysis_set |>
  select(churn, year, tenure, co_age, spend, prev_spend, X_1:X_30) |>
  pivot_longer(-churn, names_to = "predictor") |>
  group_by(predictor) |>
  roc_auc(churn, value) |>
  transmute(predictor,
            auc = .estimate,
            auc_either_direction = case_when(.estimate > 0.5 ~ .estimate,
                                             TRUE ~ 1 - .estimate),
            direction = case_when(.estimate > 0.5 ~ "higher = more churn",
                                  TRUE ~ "higher = less churn")) |>
  arrange(desc(auc_either_direction))
univariate_auc

univariate_auc |>
  slice_head(n = 15) |>
  ggplot(aes(x = auc_either_direction,
             y = fct_reorder(predictor, auc_either_direction),
             colour = direction)) +
  geom_point(size = 2.5) +
  geom_vline(xintercept = 0.5, linetype = "dashed") +
  scale_colour_manual(values = pal[c(5, 3)]) +
  labs(x = "ROC AUC of the predictor on its own", y = NULL, colour = NULL,
       title = "Top 15 numeric predictors by univariate ROC AUC") +
  theme_bw() +
  theme(legend.position = "bottom")

# 6. correlation
# year, year_acquired and tenure are strongly related, and so
# are spend and prev_spend. The X_ variables are barely correlated with eachother.
analysis_set |>
  select(year, year_acquired, tenure, co_age, spend, prev_spend, X_1:X_30) |>
  cor() |>
  corrplot::corrplot(type = "upper", diag = FALSE, tl.cex = 0.6)

##########################################################################
#LOGISTIC REGRESSION
# Define an unregularized logistic regression workflow as the baseline.
wf_logistic <-
  workflow() |> 
  add_recipe(
    recipe(formula = churn ~ ., data = analysis_set) |> 
      # Keep the customer identifier, retention-value estimate, and resampling 
      # date in the workflow, but do not use them as predictors.
      update_role(id, value_if_retained, .resample_date, 
                  new_role = 'metadata') |> 
      step_dummy(all_nominal_predictors()) |> 
      step_zv(all_predictors())) |> 
  add_model(logistic_reg(engine = 'glm'))


# Evaluate the baseline workflow with cross-validation. `tune_grid()` is used
# to apply the same resampling process used for the candidate workflows.
# `suppressWarnings()` hides the expected warning that this workflow has no
# tunable parameters.
cv_results_logistic <- 
  wf_logistic |> 
  tune_grid(folds,
            metrics = metric_set(roc_auc, recall, precision,
                                 kap, bal_accuracy, f_meas),
            control = control_grid(save_pred = TRUE, 
                                   parallel_over = 'resamples')) |> 
  suppressWarnings()

# Cross-validation assessment metrics
cv_results_logistic |> 
  collect_metrics()

# Fabapalooza can only contact 100 customers, this is that share for 2026
target_depth <- 100 / nrow(assessment_set)
target_depth

# Get the CV predictions and add the year of each fold
cv_pred_logistic <-
  cv_results_logistic |>
  collect_predictions() |>
  mutate(validation_year = analysis_set$year[.row])

# How many of the churners do we find if we contact the top 100:
# If we picked customers randomly we would find about 8.1%
gain_logistic <-
  cv_pred_logistic |>
  group_by(validation_year) |>
  gain_curve(churn, .pred_churned)

gain_logistic |>
  filter(.percent_tested >= 100 * target_depth) |>
  slice_head(n = 1) |>
  summarise(percent_tested = .percent_tested,
            percent_churners_found = .percent_found) |>
  mutate(lift = percent_churners_found / percent_tested)

gain_logistic |>
  ungroup() |>
  mutate(validation_year = factor(validation_year)) |>
  ggplot(aes(x = .percent_tested, y = .percent_found,
             colour = validation_year)) +
  geom_line() +
  geom_abline(linetype = "dashed") +
  geom_vline(xintercept = 100 * target_depth, linetype = "dotted") +
  scale_colour_manual(values = pal) +
  labs(x = "Targeting depth k/n (%)", y = "Churners found (%)",
       colour = "Validation year",
       title = "Baseline logistic regression: gain curves per CV fold",
       subtitle = "Dotted line: depth of 100 contacts in 2026; dashed: random") +
  theme_bw()

# The plan only contacts customers with a positive EV (m * p * 0.3 - 5000).
# If p is too high, customers who actually cost money end up in the plan and
# the total value looks better than it really is.Log loss checks this per year: the lower, the better.
cv_pred_logistic |>
  group_by(validation_year) |>
  mn_log_loss(churn, .pred_churned)

#Calibration plot: customers are split into 10 groups by predicted churn
# probability. For each group we compare the predicted churn with the actual
# churn. Points close to the dashed line mean the probabilities are realistic.

cv_pred_logistic |>
  mutate(decile = ntile(.pred_churned, 10)) |>
  group_by(decile) |>
  summarise(n = n(),
            mean_predicted = mean(.pred_churned),
            observed_rate  = mean(churn == "churned")) |>
  ggplot(aes(x = mean_predicted, y = observed_rate)) +
  geom_abline(linetype = "dashed") +
  geom_line(colour = pal[5]) +
  geom_point(colour = pal[5], size = 2) +
  coord_equal(xlim = c(0, 0.8), ylim = c(0, 0.8)) +
  labs(x = "Mean predicted churn probability (decile)",
       y = "Observed churn rate",
       title = "Baseline logistic regression: calibration (all CV folds)",
       subtitle = "Dashed line: perfect calibration") +
  theme_bw()

# Fit the baseline on the whole analysis set to look at the coefficients.
# Note:: glm predicts "renewed", so positive = less churn.
# tenure is NA because it is the same info as year and year_acquired (see 4. from data prep)
fit_logistic_analysis <-
  wf_logistic |>
  fit(data = analysis_set)

fit_logistic_analysis |>
  extract_fit_parsnip() |>
  tidy() |>
  arrange(p.value) |>
  print(n = Inf)


#########################################################################
# TODO: Develop and tune the candidate workflows with the cross-validation
# folds. Select and lock one workflow before using the 2026 outcomes. Fit the
# selected workflow to the complete analysis set, then assess its predictions
# against the observed outcomes in the 2026 assessment set.







########################################################################## 
# TODO: Use the 2026 assessment data to demonstrate the retention-planning
# procedure that Fabapalooza will apply after the course.




#AAAA I WAS HERE AAAA




