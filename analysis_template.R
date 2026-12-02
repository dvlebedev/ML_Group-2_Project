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


#########################################################################
# TODO: Develop and tune the candidate workflows with the cross-validation
# folds. Select and lock one workflow before using the 2026 outcomes. Fit the
# selected workflow to the complete analysis set, then assess its predictions
# against the observed outcomes in the 2026 assessment set.







########################################################################## 
# TODO: Use the 2026 assessment data to demonstrate the retention-planning
# procedure that Fabapalooza will apply after the course.




#AAAA I WAS HERE AAAA




