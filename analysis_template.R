##### -------------------------------------------------------------------------------------
##### ----------------------------- Part 0: Set up [Dr. Roos] -----------------------------
##### -------------------------------------------------------------------------------------

# Load packages
library(tidyverse)
library(tidymodels)

# You may need to install this package:
# install.packages("corrplot")
library(corrplot)

# You may need to install this package:
# install.packages("timetk")
library(timetk)

# You may need to install this package:
# install.packages(c("xgboost", "ranger"))
# install.packages(
#   "vip",
#    repos = c(
#      "https://bgreenwell.r-universe.dev",
#      "https://cloud.r-project.org"
#    )
#  )

library(vip)

# Load customer data
load('customers.RData')

# Configure parallel processing
# You may need to install this package:
# install.packages("future")
future::plan(future::multisession(
  workers = max(1, parallel::detectCores() - 1)))

# Core packages
library(tidyverse)
library(tidymodels)

# Explicit tidymodels packages
library(dials)
library(broom)
library(workflows)
library(parsnip)
library(recipes)
library(tune)
library(yardstick)
library(rsample)

# Data manipulation and visualization
library(stringr)
library(forcats)
library(ggplot2)
library(tidyr)
library(dplyr)

# Additional packages from original script
library(corrplot)
library(timetk)
library(vip)

# Parallel processing
library(future)

# Bootstrapping
library(purrr)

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

##### -------------------------------------------------------------------------------------
##### ----------------------------- Part 1.1: Data Prep [Ryan] ----------------------------
##### -------------------------------------------------------------------------------------

# We only look at the analysis set (2016-2025) here. The 2026 outcomes are
# not used until the final model is chosen, otherwise our choices could be
# influenced by the 2026 data (data leakage).

# The template only creates the analysis set, so here I saved the 2026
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


##### -------------------------------------------------------------------------------------
##### -------------------------- Part 1.2: Logistic Regression [Ryan] ---------------------
##### -------------------------------------------------------------------------------------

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
            metrics = metric_set(mn_log_loss, roc_auc, recall, precision,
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
# the total value looks better than it really is. 
# Log loss checks this per year: the lower, the better.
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

##### -------------------------------------------------------------------------------------
##### ---------------------------- Part 2.1: Boosted Trees [Denis] ------------------------
##### -------------------------------------------------------------------------------------

##### 2.1.1 Setting up the functional environment for boosted class. trees ----------------

# The retention plan uses p directly in EV = m * p * 0.3 - 5000, so
# we need probabilities that rank customers well and realistic. Log loss
# checks both at once (lower = better), so that's what we tune and select on.
# It's listed first because tune uses the first metric as the default.
# roc_auc is there for ranking, and the rest are the same ones Ryan used for the
# baseline so we can compare like for like.
tree_metrics <- metric_set(mn_log_loss, roc_auc, accuracy, recall, precision,
                           kap, bal_accuracy, f_meas)

# Same metadata as the baseline, two changes:
# * We drop year and year_acquired. Trees can't extrapolate: every validation
#   year (and 2026) is later than anything in training, so the trees would
#   just treat it as "the last year we saw". Tenure already carries the
#   useful part (how long someone has been a customer).
# * size becomes a simple 1-2-3 score (Small < Medium < Large). That's more
#   natural for a tree than the linear/quadratic terms the baseline gets.
rec_trees <-
  recipe(formula = churn ~ ., data = analysis_set) |>
  update_role(id, value_if_retained, .resample_date,
              new_role = 'metadata') |>
  step_rm(year, year_acquired) |>
  step_ordinalscore(size)

# xgboost only takes numbers, so here the factors become 0/1 columns
rec_xgb <-
  rec_trees |>
  step_dummy(all_nominal_predictors(), one_hot = TRUE) |>
  step_zv(all_predictors())

# tuning helper function
get_cv_preds <- function(tune_results, params, model_name) {
  tune_results |>
    collect_predictions(parameters = params) |>
    mutate(validation_year = analysis_set$year[.row],
           model = model_name)}

##### 2.1.2 Model Specification setting ---------------------------------------------------

spec_xgb <-
  boost_tree(trees = tune(),
             learn_rate = tune(),
             tree_depth = tune(),
             min_n = tune()) |>
  set_engine('xgboost', nthread = 1) |>
  set_mode('classification')

wf_xgb <-
  workflow() |>
  add_recipe(rec_xgb) |>
  add_model(spec_xgb)

##### 2.1.3 Tuning ------------------------------------------------------------------------

xgb_params <-
  wf_xgb |>
  extract_parameter_set_dials() |>
  update(trees = trees(range = c(50, 2000)),
         learn_rate = learn_rate(range = c(-3, -1)),  # 0.001 to 0.1
         tree_depth = tree_depth(range = c(1, 6)),
         min_n = min_n(range = c(5, 60)))

set.seed(2101)
xgb_grid <- grid_space_filling(xgb_params, size = 25)

set.seed(2102)
cv_results_xgb_grid <-
  wf_xgb |>
  tune_grid(folds,
            grid = xgb_grid,
            metrics = tree_metrics,
            control = control_grid(save_pred = TRUE,
                                   parallel_over = 'resamples'))

# Bayesian search on top of the grid: 20 more candidates, stops early if
# 10 in a row don't improve log loss.
set.seed(2103)
cv_results_xgb <-
  wf_xgb |>
  tune_bayes(folds,
             initial = cv_results_xgb_grid,
             param_info = xgb_params,
             iter = 20,
             metrics = tree_metrics,
             control = control_bayes(no_improve = 10,
                                     save_pred = TRUE,
                                     parallel_over = 'resamples'))

##### 2.1.4 Tuning Visualization -----------------------------------------------------------

##### 2.1.4.1 Functional set-up (can run as a single chunk, don't pay attention here)
xgb_metrics <-
  cv_results_xgb |>
  collect_metrics()

xgb_metrics_long <-
  cv_results_xgb |>
  collect_metrics() |>
  filter(.metric %in% c('mn_log_loss', 'roc_auc', 'accuracy')) |>
  mutate(learn_rate = log10(learn_rate)) |>
  pivot_longer(c(trees, min_n, tree_depth, learn_rate),
               names_to = 'parameter', values_to = 'value') |>
  mutate(parameter = factor(parameter,
                            levels = c('trees', 'min_n', 'tree_depth', 'learn_rate'),
                            labels = c('# of trees', 'min node size (min_n)',
                                       'tree depth', 'log10(learning rate)')))

xgb_one_se <-
  cv_results_xgb |>
  collect_metrics() |>
  filter(.metric == 'mn_log_loss') |>
  slice_min(mean, n = 1, with_ties = FALSE) |>
  mutate(cutoff = mean + std_err) |>
  pull(cutoff)

xgb_profile <-
  xgb_metrics_long |>
  group_by(parameter, .metric) |>
  mutate(bin = if (first(parameter) == 'tree depth') value else ntile(value, 5)) |>
  group_by(parameter, .metric, bin) |>
  mutate(x = median(value)) |>
  # best = lowest log loss, highest AUC / accuracy
  slice_max(if_else(.metric == 'mn_log_loss', -mean, mean),
            n = 1, with_ties = FALSE) |>
  ungroup()

plot_xgb_metric <- function(metric, y_label, title) {
  xgb_profile |>
    filter(.metric == metric) |>
    ggplot(aes(x = x, y = mean,
               ymin = mean - std_err, ymax = mean + std_err)) +
    geom_line(colour = pal[5]) +
    geom_pointrange(colour = pal[5], size = 0.3) +
    facet_wrap(~ parameter, nrow = 1, scales = 'free_x') +
    labs(x = NULL, y = paste(y_label, '(+- 1 SE)'), title = title,
         caption = 'Each point: best candidate within that value/bin') +
    theme_bw()}

##### 2.1.4.2 Plots (migh be useful for presentation)

# 2.1a: How log loss moves with each parameter. Each dot is one candidate.
cv_results_xgb |>
  autoplot(metric = 'mn_log_loss') +
  labs(title = "Boosted trees: CV log loss per tuning parameter") +
  theme_bw()

# 2.1b: log loss vs. key hyperparam-s
plot_xgb_metric('mn_log_loss', 'CV log loss',
                'Boosted trees: CV log loss per tuning parameter') +
  geom_hline(yintercept = xgb_one_se, linetype = 'dashed') +
  labs(subtitle = 'Dashed line: best log loss + 1 SE (one-SE rule cut-off)')

# 2.1c: ROC AUC vs. key hyperparam-s
plot_xgb_metric('roc_auc', 'CV ROC AUC',
                'Boosted trees: CV ROC AUC per tuning parameter')

# 2.1d: Accuracy vs. key hyperparam-s
plot_xgb_metric('accuracy', 'CV accuracy',
                'Boosted trees: CV accuracy per tuning parameter') +
  geom_hline(yintercept = mean(analysis_set$churn == 'renewed'),
             linetype = 'dotted') +
  labs(subtitle = 'Dotted line: accuracy of predicting "renewed" for everyone')

# 2.1e: Final ranked list of candidate models after applying 1SE rule
cv_results_xgb |>
  collect_metrics() |>
  filter(.metric == 'mn_log_loss', mean <= xgb_one_se) |>
  arrange(tree_depth, trees) |>
  select(tree_depth, trees, learn_rate, min_n,
         log_loss = mean, std_err, .config)

##### 2.1.5 Picking the final setting ------------------------------------------------------

# 1SE rule: take the simplest model whose log loss is within 1 SE of the best one.
# "Simplest" here = shallowest trees, then fewest trees. With only 6 folds the SE is rough,
# but it stops us from chasing a tiny meaningless improvement.
best_xgb <-
  cv_results_xgb |>
  select_by_one_std_err(tree_depth, trees, metric = 'mn_log_loss')
best_xgb

# CV metrics of the chosen settings
cv_results_xgb |>
  collect_metrics() |>
  filter(.config == best_xgb$.config)

cv_pred_xgb <- get_cv_preds(cv_results_xgb, best_xgb, "Boosted trees")

##### 2.1.5 Full analysis set fit + variable importance ------------------------------------

fit_xgb_analysis <-
  wf_xgb |>
  finalize_workflow(best_xgb) |>
  fit(data = analysis_set)

fit_xgb_analysis |>
  extract_fit_parsnip() |>
  vip(num_features = 15, plot_args = list(fill = pal[2])) +
  labs(title = "Boosted trees: top 15 predictors (gain)") +
  theme_bw()


##### -------------------------------------------------------------------------------------
##### ---------------------------- Part 2.2: Random Forest [Denis] ------------------------
##### -------------------------------------------------------------------------------------

# Why a random forest as the third family: it combines trees in a totally
# different way than boosting (averaging lots of deep, de-correlated trees
# vs. adding small corrections one after another), it's robust and doesn't
# need much tuning. So it's a good check on whether boosting is really
# adding something.

##### 2.2.1 Model Specification -----------------------------------------------------------

spec_rf <-
  rand_forest(mtry = tune(),
              min_n = tune(),
              trees = 1000) |>
  set_engine('ranger', importance = 'permutation', num.threads = 1) |>
  set_mode('classification')

wf_rf <-
  workflow() |>
  add_recipe(rec_trees) |>
  add_model(spec_rf)

##### 2.2.2 Model Tuning -----------------------------------------------------------------

rf_grid <- crossing(mtry  = c(2, 4, 6, 9, 13),
                    min_n = c(5, 10, 20, 40, 80))

set.seed(2201)
cv_results_rf <-
  wf_rf |>
  tune_grid(folds,
            grid = rf_grid,
            metrics = tree_metrics,
            control = control_grid(save_pred = TRUE,
                                   parallel_over = 'resamples'))

# Tuning results
cv_results_rf |>
  show_best(metric = 'mn_log_loss', n = 10)

##### 2.2.3 Visualization ----------------------------------------------------------------

cv_results_rf |>
  collect_metrics() |>
  filter(.metric == 'mn_log_loss') |>
  ggplot(aes(x = mtry, y = mean, colour = factor(min_n))) +
  geom_line() +
  geom_point() +
  scale_colour_manual(values = pal) +
  labs(x = "mtry (predictors tried per split)", y = "CV log loss",
       colour = "min_n",
       title = "Random forest: CV log loss per tuning setting") +
  theme_bw()

cv_results_rf |>
  collect_metrics() |>
  filter(.metric %in% c('mn_log_loss', 'roc_auc', 'accuracy')) |>
  ggplot(aes(x = mtry, y = mean,
             ymin = mean - std_err, ymax = mean + std_err,
             colour = factor(min_n))) +
  geom_line(position = position_dodge(width = 1)) +
  geom_pointrange(size = 0.2, position = position_dodge(width = 1)) +
  facet_wrap(~ .metric, ncol = 1, scales = 'free_y') +
  scale_colour_manual(values = pal) +
  labs(x = "mtry (predictors tried per split)", y = "CV mean +- 1 SE",
       colour = "min_n",
       title = "Random forest: CV metrics per tuning setting") +
  theme_bw() +
  theme(legend.position = 'bottom')

##### 2.2.4 Picking the final setting -----------------------------------------------------

# Same one-SE rule. Simplest for a forest = biggest nodes first (smoother trees), then 
# smallest mtry.
best_rf <-
  cv_results_rf |>
  select_by_one_std_err(desc(min_n), mtry, metric = 'mn_log_loss')
best_rf

cv_results_rf |>
  collect_metrics() |>
  filter(.config == best_rf$.config)

cv_pred_rf <- get_cv_preds(cv_results_rf, best_rf, "Random forest")

##### 2.2.5 Full analysis set fit + variable importance ------------------------------------

set.seed(2202)
fit_rf_analysis <-
  wf_rf |>
  finalize_workflow(best_rf) |>
  fit(data = analysis_set)

fit_rf_analysis |>
  extract_fit_parsnip() |>
  vip(num_features = 15, plot_args = list(fill = pal[2])) +
  labs(title = "Random forest: top 15 predictors (permutation)") +
  theme_bw()


#########################################################################
# TODO: Develop and tune the candidate workflows with the cross-validation
# folds. Select and lock one workflow before using the 2026 outcomes. 

##### M3: Model Evaluation and Comparison (Emily)------------------------------------

# The purpose of this section is to compare the three candidate models:
# 1. Logistic Regression (baseline model)
# 2. XGBoost (boosted classification trees)
# 3. Random Forest
#
# We evaluate the models based on:
# - Log Loss: evaluates the quality of predicted probabilities (lower is better).
# - ROC AUC: evaluates how well the model distinguishes churners from non-churners
#            (higher is better).
# - Gain Curve: shows the percentage of actual churners found at different
#               targeting depths.
# - Gain at Top 100: measures the percentage of all actual churners identified
#                    by contacting the 100 highest-risk customers.
# - Precision at Top 100: measures the percentage of contacted customers
#                         who actually churned.
# - Lift at Top 100: measures the improvement over random selection.
#
# All metrics are evaluated using the six time-ordered cross-validation folds.


##### 3.1 Prepare Cross-validation Metrics -----------------------------------

# Logistic Regression
# Since Logistic Regression has no tuning parameters,
# we use its full cross-validation results.

logistic_summary <-
  cv_results_logistic |>
  collect_metrics() |>
  filter(.metric %in% c("mn_log_loss", "roc_auc")) |>
  mutate(model = "Logistic Regression")


# XGBoost
# Keep only the selected hyperparameter configuration.

xgb_summary <-
  cv_results_xgb |>
  collect_metrics() |>
  filter(
    .config == best_xgb$.config,
    .metric %in% c("mn_log_loss", "roc_auc")
  ) |>
  mutate(model = "XGBoost")


# Random Forest
# Keep only the selected hyperparameter configuration.

rf_summary <-
  cv_results_rf |>
  collect_metrics() |>
  filter(
    .config == best_rf$.config,
    .metric %in% c("mn_log_loss", "roc_auc")
  ) |>
  mutate(model = "Random Forest")


# Combine the selected model results.

cv_metrics_comparison <-
  bind_rows(
    logistic_summary,
    xgb_summary,
    rf_summary
  ) |>
  select(model, .metric, mean, std_err) |>
  arrange(.metric, mean)


# Display the cross-validation metrics.

cv_metrics_comparison


##### 3.2 Visualize CV Log Loss and ROC AUC -------------------------------

# Prepare readable metric labels.

cv_metrics_plot <-
  cv_metrics_comparison |>
  mutate(
    metric = recode(
      .metric,
      mn_log_loss = "CV Log Loss",
      roc_auc = "CV ROC AUC"
    )
  )


# Compare the mean CV performance of the three models.
# Error bars represent mean +/- one standard error.
#
# Log Loss: lower is better.
# ROC AUC: higher is better.

ggplot(
  cv_metrics_plot,
  aes(
    x = model,
    y = mean,
    ymin = mean - std_err,
    ymax = mean + std_err
  )
) +
  geom_pointrange(
    colour = pal[5],
    size = 0.3
  ) +
  facet_wrap(
    ~ metric,
    scales = "free_y"
  ) +
  coord_flip() +
  labs(
    x = NULL,
    y = "Cross-validation mean (+/- 1 SE)",
    title = "Model comparison: Log Loss and ROC AUC",
    subtitle = "Selected model configurations across six CV folds"
  ) +
  theme_bw()


##### 3.3 Prepare Gain Curves -----------------------------------------------

# Calculate the targeting depth based on the 2026 assessment set.
#
# Fabapalooza can contact at most 100 customers.
# This percentage represents the share of customers corresponding
# to 100 contacts in the 2026 assessment set.
#
# It is used as a reference line on the gain curve.

target_depth <- min(100 / nrow(assessment_set), 1)

target_depth


# Combine predictions from all three models.
# Standardize model names to ensure consistency.

cv_predictions_all <-
  bind_rows(
    cv_pred_logistic |>
      mutate(model = "Logistic Regression"),
    
    cv_pred_xgb |>
      mutate(model = "XGBoost"),
    
    cv_pred_rf |>
      mutate(model = "Random Forest")
  )


# Check that all three models are included.

cv_predictions_all |>
  distinct(model)


# Calculate gain curves separately for each model and validation year.
#
# gain_curve() ranks customers according to predicted churn probability.
# The x-axis represents the percentage of customers contacted.
# The y-axis represents the percentage of actual churners found.

gain_all_models <-
  cv_predictions_all |>
  group_by(model, validation_year) |>
  gain_curve(churn, .pred_churned)


# Visualize the gain curves.
#
# Each panel represents one model.
# Different colours represent different validation years.
# The dashed diagonal line represents random selection.
# The dotted vertical line represents the 2026 targeting depth.

gain_all_models |>
  ungroup() |>
  mutate(validation_year = factor(validation_year)) |>
  ggplot(
    aes(
      x = .percent_tested,
      y = .percent_found,
      colour = validation_year
    )
  ) +
  geom_line() +
  geom_abline(linetype = "dashed") +
  geom_vline(
    xintercept = 100 * target_depth,
    linetype = "dotted"
  ) +
  facet_wrap(~ model, nrow = 1) +
  scale_colour_manual(values = pal) +
  labs(
    x = "Targeting depth k/n (%)",
    y = "Churners found (%)",
    colour = "Validation year",
    title = "Gain curves: comparison of three models",
    subtitle = paste(
      "Dotted line: targeting depth of 100 customers in 2026;",
      "dashed line: random selection"
    )
  ) +
  theme_bw() +
  theme(
    legend.position = "bottom"
  )


##### 3.4 Calculate Gain, Precision and Lift at Top 100 ----------------------

# Simulate the business capacity constraint:
# Fabapalooza can contact at most 100 customers.
#
# For each model and validation year:
# 1. Rank customers by predicted churn probability.
# 2. Select the 100 customers with the highest predicted churn risk.
# 3. Count how many selected customers actually churned.
# 4. Calculate Gain, Precision and Lift.
#
# Gain:
# Percentage of all actual churners identified within the selected 100.
#
# Precision:
# Percentage of the selected 100 customers who actually churned.
#
# Lift:
# Improvement in Gain compared with random selection.
#
# If a validation fold has fewer than 100 customers,
# all available customers will be selected.

top100_validation <-
  cv_predictions_all |>
  group_by(model, validation_year) |>
  arrange(
    desc(.pred_churned),
    .row,
    .by_group = TRUE
  ) |>
  mutate(
    total_customers = n(),
    total_churners = sum(churn == "churned")
  ) |>
  slice_head(n = 100) |>
  summarise(
    customers_contacted = n(),
    churners_found = sum(churn == "churned"),
    total_churners = first(total_churners),
    total_customers = first(total_customers),
    
    # Gain: percentage of all actual churners identified.
    gain_top100 = if_else(
      total_churners > 0,
      churners_found / total_churners * 100,
      NA_real_
    ),
    
    # Precision: percentage of contacted customers who actually churned.
    precision_top100 = if_else(
      customers_contacted > 0,
      churners_found / customers_contacted * 100,
      NA_real_
    ),
    
    # Targeting depth: percentage of all customers contacted.
    targeting_depth =
      customers_contacted / total_customers * 100,
    
    # Lift: improvement relative to random selection.
    lift_top100 = if_else(
      targeting_depth > 0,
      gain_top100 / targeting_depth,
      NA_real_
    ),
    
    .groups = "drop"
  )


# Display results for each model and validation fold.

top100_validation


# Check the number of customers contacted and churners found.

top100_validation |>
  select(
    model,
    validation_year,
    customers_contacted,
    total_customers,
    churners_found,
    total_churners,
    gain_top100,
    precision_top100,
    lift_top100
  ) |>
  arrange(model, validation_year)


# Check whether each fold contains at least 100 customers.

top100_validation |>
  group_by(model) |>
  summarise(
    number_of_folds = n(),
    minimum_customers_contacted = min(customers_contacted),
    maximum_customers_contacted = max(customers_contacted),
    .groups = "drop"
  )


##### 3.5 Summarise Gain, Precision and Lift across CV Folds ---------------

# Calculate average targeting performance across validation folds.
#
# Gain: average percentage of actual churners identified.
# Precision: average percentage of contacted customers who actually churned.
# Lift: average improvement relative to random selection.
#
# Standard error indicates uncertainty around the average performance.

gain_comparison <-
  top100_validation |>
  group_by(model) |>
  summarise(
    mean_gain_top100 =
      mean(gain_top100, na.rm = TRUE),
    
    mean_precision_top100 =
      mean(precision_top100, na.rm = TRUE),
    
    mean_lift_top100 =
      mean(lift_top100, na.rm = TRUE),
    
    mean_targeting_depth =
      mean(targeting_depth, na.rm = TRUE),
    
    std_err_gain =
      sd(gain_top100, na.rm = TRUE) /
      sqrt(sum(!is.na(gain_top100))),
    
    std_err_precision =
      sd(precision_top100, na.rm = TRUE) /
      sqrt(sum(!is.na(precision_top100))),
    
    std_err_lift =
      sd(lift_top100, na.rm = TRUE) /
      sqrt(sum(!is.na(lift_top100))),
    
    .groups = "drop"
  ) |>
  arrange(desc(mean_gain_top100))


# Display the average Gain, Precision and Lift comparison.

gain_comparison


##### 3.6 Visualize Gain, Precision and Lift at Top 100 ---------------------

# Prepare data for the combined point-range plot.

gain_lift_plot_data <-
  bind_rows(
    gain_comparison |>
      transmute(
        model,
        metric = "Gain at Top 100 (%)",
        mean = mean_gain_top100,
        std_err = std_err_gain
      ),
    
    gain_comparison |>
      transmute(
        model,
        metric = "Precision at Top 100 (%)",
        mean = mean_precision_top100,
        std_err = std_err_precision
      ),
    
    gain_comparison |>
      transmute(
        model,
        metric = "Lift at Top 100",
        mean = mean_lift_top100,
        std_err = std_err_lift
      )
  ) |>
  mutate(
    model = factor(
      model,
      levels = c(
        "Random Forest",
        "XGBoost",
        "Logistic Regression"
      )
    )
  )


# Calculate random-selection reference lines.
#
# Gain baseline:
# Expected Gain from random selection equals the targeting depth.
#
# Precision baseline:
# Expected Precision from random selection equals the overall churn rate.
#
# Lift baseline:
# Lift of random selection equals 1.

reference_lines <-
  tibble(
    metric = c(
      "Gain at Top 100 (%)",
      "Precision at Top 100 (%)",
      "Lift at Top 100"
    ),
    baseline = c(
      mean(top100_validation$targeting_depth),
      
      mean(
        top100_validation$total_churners /
          top100_validation$total_customers * 100
      ),
      
      1
    )
  )


# Visualize Gain, Precision and Lift together.
#
# Points represent mean performance across CV folds.
# Error bars represent mean +/- one standard error.
# Dashed lines represent random-selection baselines.

ggplot(
  gain_lift_plot_data,
  aes(
    x = mean,
    y = model,
    xmin = mean - std_err,
    xmax = mean + std_err
  )
) +
  geom_vline(
    data = reference_lines,
    aes(xintercept = baseline),
    linetype = "dashed",
    inherit.aes = FALSE
  ) +
  geom_pointrange(
    colour = pal[5],
    size = 0.3
  ) +
  facet_wrap(
    ~ metric,
    scales = "free_x"
  ) +
  scale_x_continuous(
    limits = c(0, NA),
    expand = expansion(mult = c(0, 0.05))
  ) +
  labs(
    x = NULL,
    y = NULL,
    title = "Model comparison: Gain, Precision and Lift at Top 100",
    subtitle = "Mean across CV folds; error bars: +/- 1 SE"
  ) +
  theme_bw()


##### 3.7 Final Model Comparison Table --------------------------------------

# Combine the main model evaluation metrics:
# - CV Log Loss
# - CV ROC AUC
# - Average Gain at Top 100
# - Average Precision at Top 100
# - Average Lift at Top 100

final_model_comparison <-
  cv_metrics_comparison |>
  select(model, .metric, mean) |>
  pivot_wider(
    names_from = .metric,
    values_from = mean
  ) |>
  left_join(
    gain_comparison,
    by = "model"
  ) |>
  select(
    model,
    cv_log_loss = mn_log_loss,
    cv_roc_auc = roc_auc,
    gain_top100 = mean_gain_top100,
    precision_top100 = mean_precision_top100,
    lift_top100 = mean_lift_top100
  ) |>
  arrange(cv_log_loss)



##### -------------------------------------------------------------------------------------
##### ---------------------------- Part 4: Evaluating the final models [Melle] ------------
##### -------------------------------------------------------------------------------------

##### 4.1: Fit the selected workflows to the complete analysis set ------------------------------------

#The workflows have been fit to the complete analysis set already by my colleagues:

fit_logistic_analysis #logistic regression fit to the full analysis set
fit_xgb_analysis #boosted trees fit to the full analysis set
fit_rf_analysis #random forest fit to full analysis set

##### 4.2: Choose the final model fit ------------------------------------

# Display the final comparison table.
final_model_comparison

#Based on the cross-validation results, Random Forest is selected as the final model.
#Although XGBoost achieved slightly stronger overall predictive performance—indicated by
#lower log-loss and higher ROC-AUC—Random Forest performed better on the metrics most
#aligned with the business objective.
#
#Fabapalooza's primary goal is to retain customers likely to churn, subject to a maximum
#outreach capacity of 100 customers. Because Random Forest delivers higher gain, lift, and
#precision for targeted outreach—with only a small trade-off in overall predictive metrics—it
#is the preferred choice.

final_fit <- fit_rf_analysis

#outreach capacity (maximum of 100 companies for intervention)
k <- 100

##### 4.3: Assess its predictions against the observed outcomes in the 2026 assessment set. ------------------------------------

###### 4.3.1 Get the predictions  ------------------------------------

#get the predictions of the final model on the assessment set
assessment_predictions <- augment(final_fit, new_data = assessment_set)


#get the metrics on the assessment set
assessment_metrics <- metric_set(
  accuracy, kap, sens, spec, precision, f_meas, bal_accuracy, roc_auc, pr_auc, mn_log_loss
)

assessment_predictions %>% 
  assessment_metrics(truth = churn, .pred_churned, estimate = .pred_class)
#this works correctly, now we can get some metrics

######  4.3.2 Get some metrics ------------------------------------

#probability based metrics
probability_metrics <- bind_rows(
  mn_log_loss(
    assessment_predictions,
    truth = churn,
    .pred_churned
  ),
  roc_auc(
    assessment_predictions,
    truth = churn,
    .pred_churned
  ),
  pr_auc(
    assessment_predictions,
    truth = churn,
    .pred_churned
  )
)

#class based metrics
classification_metrics <- bind_rows(
  accuracy(
    assessment_predictions,
    truth = churn,
    estimate = .pred_class
  ),
  sens(
    assessment_predictions,
    truth = churn,
    estimate = .pred_class,
    event_level = "first"
  ),
  spec(
    assessment_predictions,
    truth = churn,
    estimate = .pred_class,
    event_level = "first"
  ),
  precision(
    assessment_predictions,
    truth = churn,
    estimate = .pred_class,
    event_level = "first"
  ),
  f_meas(
    assessment_predictions,
    truth = churn,
    estimate = .pred_class,
    event_level = "first"
  ),
  bal_accuracy(
    assessment_predictions,
    truth = churn,
    estimate = .pred_class,
    event_level = "first"
  )
)

#sweet, now that that is done, combine them into one single container:

assessment_metrics <- bind_rows(
  probability_metrics,
  classification_metrics
)

#actual churn rate from the assessment set
assessment_predictions  %>% 
  summarise(
    total_customers = n(),
    actual_churners = sum(churn == "churned"),
    churn_rate = mean(churn == "churned") * 100
  )

##### 4.3.3 Interpret probability and classification metrics ------------------------------------



#and view!
probability_metrics
#mean log-loss measures the probability calibration and confidence penalties. 
#We compare the metric to a baseline that predicts the base churn rate for each model:
churn_rate <- mean(assessment_set$churn == "churned")
baseline_log_loss <- -(churn_rate * log(churn_rate) + (1 - churn_rate) * log(1 - churn_rate))
churn_rate
baseline_log_loss
#because 0.512 is lower than 0.575, we beat the naïve bseline, meaning predicted probabilities add real signal
#the ROC AUC states that there is a 73% chance the random forest assigns a higher churn probability to a customer
#who actually churned than to a randomly selected renewer
#The PR-AUC is precision of all recall levels for the minory churned class which has a chance of 26.2%.
#The PR AUC of 0.489 is approximately 1.87 times the random baseline of 0.262, confirming a strong concentration of true churners among higher
#risk predictions

classification_metrics
#accuracy is quite high due to renewed being the majority class
#only about 1 in 5 actual churners are flagged correctly
#precision states that 3 in 5 customers that are flagged as churned actually churn
#but the model is excellent at identifying renewals (95%)
#F1 score is the harmonic mean of precision and recall (sensitivity) for the positive class (churned)
#Balanced accuracy is 57.8%, indicating that the model performs considerably better at identifying renewals than churners. 
#This reflects the relatively low sensitivity of the model at the default 0.5 classification threshold.


##### 4.4 Top-100 Targeting Performance ------------------------------------

#of course we are most interested in the top 100 targeting performance.
#the cv-comparison calculates gain, precision and lift at the top 100. So we should reproduce these
#first we rank the 2026 customers by predicted churn possibility

top100_assessment <-
  assessment_predictions %>% 
  arrange(desc(.pred_churned)) %>% 
  slice_head(n = 100)

#calculate metrics
top100_metrics <-
  assessment_predictions  %>% 
  summarise(
    #get general information
    total_customers = n(),
    total_churners = sum(churn == "churned"),
    customers_contacted = min(100, n()),
    targeting_depth = customers_contacted / total_customers * 100,
    
    #model metrics
    churners_found = sum(top100_assessment$churn == "churned"),
    #percentage of all actual churners identified
    gain = if_else(total_churners > 0,churners_found / total_churners * 100,NA_real_),
    #percentage of contacted customers who actually churned
    precision = churners_found / customers_contacted * 100,
    # Improvement over random selection
    lift = gain / targeting_depth,
    
    #random selection baseline
    random_precision      = total_churners / total_customers * 100, 
    random_gain           = targeting_depth,
    extra_churners_found  = churners_found - (customers_contacted * total_churners / total_customers)
  )

top100_metrics
#out of 1234 total customers and 323 actual churners, contacting the top 100 highest-risk customers with this final fitted model finds 58 churners
#the targeting depth is 8.10%, meaning the 100 contacted customers represent 8.10% of the 1234 total customers
#precision is 58%, so 58 out of the 100 customers we contact actually churn (compared to the overall random base churn rate of ~26.2%)
#gain is 18.0%, meaning contacting these 100 customers captures 18.0% of all 323 churners in the test set 
#lift is 2.22, meaning we find 2.22 times as many churners as random selection of 100 customers.
#overall, reaching out to just 8.1% of customers captures nearly 18% of all churners at more than double the random hit rate

# gain curve

#quick version
assessment_predictions %>% 
  gain_curve(churn, .pred_churned) %>% 
  autoplot()

#neat version for presentation

assessment_gain <-
  assessment_predictions  %>% 
  gain_curve(
    truth = churn,
    .pred_churned
  )

ggplot(
  assessment_gain,
  aes(x = .percent_tested,y = .percent_found)) +
  scale_colour_manual(values = pal) +
  geom_line(
    colour = pal[5],
    linewidth = 1
  ) +
  geom_abline(
    linetype = "dashed"
  ) +
  geom_vline(
    xintercept = 100 / nrow(assessment_set) * 100,
    linetype = "dotted"
  ) +
  labs(
    x = "Percentage of customers targeted",
    y = "Percentage of churners identified",
    title = "Random Forest Gain Curve",
    subtitle = "Dotted line represents the 100-customer intervention capacity",
    caption = "2026 Assessment Set"
  ) +
  theme_bw()

#this gain curve shows % of all churners captured against the % of customers targeted, where the dashed line = random targeting
#dotted vertical line marks the 100-customer cap, which captures about 18% of churners (58 of 323) vs. ~8.1% at random
#orange curve stays well above the random diagonal across all targeting depths, capturing circa 50% of churners by targeting around 25% of customers

##### 4.5 Calibration ------------------------------------------------------

# Calibration shows whether a model systematically overestimates or underestimates probability of churn
calibration_data <-
  assessment_predictions %>% 
  mutate(
    decile = ntile(.pred_churned, 10)
  ) %>% 
  group_by(decile) %>% 
  summarise(
    customers = n(),
    mean_predicted = mean(.pred_churned),
    observed_churn_rate = mean(churn == "churned"),
    .groups = "drop"
  )

ggplot(
  calibration_data,
  aes(
    x = mean_predicted,
    y = observed_churn_rate
  )
) +
  scale_colour_manual(values = pal) +
  geom_abline(linetype = "dashed") +
  geom_line(colour = pal[5]) +
  geom_point(size = 2) +
  coord_equal() +
  labs(
    x = "Mean predicted churn probability",
    y = "Observed churn rate",
    title = "Random Forest calibration",
    subtitle = "Dashed line represents perfect calibration",
    caption = "2026 Assessment Set"
  ) +
  theme_bw()

#dashed line = perfect calibration
#We observe that the model is pretty well-calibrated in the start, close to the line. For low observed churn rate the model overestimates churn, and for high
#observed churn rate the model underestimates churn

##### 4.6 Confusion Matrix -------------------------------------------------

assessment_predictions %>% 
  conf_mat(truth = churn, estimate = .pred_class)
#the model misses quite a lot of actual churners with only 67 true positives and 256 false negatives. 
#FOR CLASS INTERPRETATIONS LOOK UP! (SENSITIVITY, F1, ACCURACY ETC.)

#make ROC curve
#quick version
assessment_predictions %>% 
  roc_curve(churn, .pred_churned) %>% 
  autoplot()

#neat version for the presentation
roc_curve(
  assessment_predictions,
  truth = churn,
  .pred_churned
)  %>% 
  autoplot() +
  labs(
    title = "Random Forest ROC Curve",
    subtitle = "Dotted line represents random classifier",
    caption = "2026 Assessment Set"
  ) +
  scale_colour_manual(values = pal) +
  theme_bw()

#The curve plots sensitivity (recall) against 1-specificity, solidly discriminating above random chance. 
#Climbing away quite steeply at first, and levelling off gradually..

#pr curve

#quick version
assessment_predictions %>% 
  pr_curve(churn, .pred_churned) %>% 
  autoplot()

#more detailed version for presentation
pr_curve(
  assessment_predictions,
  truth = churn,
  .pred_churned
) %>%
  autoplot() +
  geom_hline(
    yintercept = top100_metrics$random_precision / 100,
    linetype = "dotted",
    colour = "grey45"
  ) +
  geom_point(
    data = top100_metrics,
    aes(x = churners_found / total_churners, y = precision / 100),
    colour = "#D93025",
    size = 3.5
  ) +
  geom_text(
    data = top100_metrics,
    aes(
      x = churners_found / total_churners,
      y = precision / 100,
      label = sprintf("k = 100\n(58%% precision, 18%% recall)")
    ),
    hjust = -0.12,
    vjust = -0.35,
    size = 3.5,
    colour = "#D93025",
    fontface = "bold"
  ) +
  labs(
    title = "Random Forest PR Curve",
    subtitle = "Top-100 customer cutoff",
    x = "Recall",
    y = "Precision",
    caption = "2026 Assessment Set"
  ) +
  theme_bw(base_size = 13)

#The PR curve plots recall (% actual positives a classification model correctly identifies TP/(TP+FN))against precision.
#On the righ hand side we see that precision lands on 26.2% of the assesment set, which equals the proportion of positive cases in the dataset.
#At more strict probability thresholds, precision peaks at around 70-80% before dropping to 60%.If the threshold is tuned to catch 50% of all churners (recall = 0.5)
#Roughly 1 in 2 flagged customers will actually churn (precision), which is nearly double the baseline rate of 26.2%. Pushing recall beyond 50% causes precision to 
#steadily decline.
#The red dot sits at the transition from noisy, high-precision left-tail to the flatter mid plateua, where out of 100 customers 58% churned, at 18% extra churners found.

#lift curve
assessment_predictions %>% 
  lift_curve(churn, .pred_churned) %>% 
  autoplot()


#variable importance

final_fit %>% 
  extract_fit_parsnip() %>% 
  vip(geom = "point", num_features = 12) +
  theme_bw()

#not as important, as focus is mostly on prediction.

########################################################################## 
##### -------------------------------------------------------------------------------------
##### ---------------------------- Part 5: Retention Plan [Ricardo] ------------------------
##### -------------------------------------------------------------------------------------


##### 5.1 Calculate expected incremental value --------------------------------------------

# The final random forest model gives us the predicted churn probability
# for each customer in the 2026 assessment set.
# We now combine these probabilities with the estimated contribution margin
# if the customer is retained.

# Business assumptions given in the assignment:
# Each retention effort costs EUR 5000.
# 30% of contacted customers who would otherwise churn are retained.
# Fabapalooza can contact a maximum of 100 customers.

retention_cost <- 5000
retention_success <- 0.30
retention_capacity <- 100

# Expected incremental value of contacting customer i:
# EV = m * p * 0.3 - 5000
# p = predicted probability of churn
# m = estimated contribution margin if retained

# We use the predicted probabilities, not the predicted classes or the
# actual churn outcomes. The 0.5 classification threshold is therefore
# not relevant for the retention plan.

retention_candidates <-
  assessment_predictions |>
  select(id, .pred_churned, value_if_retained) |>
  mutate(
    expected_retention_probability = .pred_churned * retention_success,
    expected_gross_value =
      expected_retention_probability * value_if_retained,
    expected_value = expected_gross_value - retention_cost
  ) |>
  arrange(desc(expected_value), id)

# Check that we have one observation per customer, valid probabilities
# and no missing values in the variables used for the retention plan.

stopifnot(
  n_distinct(retention_candidates$id) == nrow(retention_candidates),
  all(is.finite(retention_candidates$.pred_churned)),
  all(retention_candidates$.pred_churned >= 0),
  all(retention_candidates$.pred_churned <= 1),
  all(is.finite(retention_candidates$value_if_retained))
)

# Overview of the calculated expected values
retention_candidates |>
  head(10)


##### 5.2 Select customers for the retention plan ------------------------------------------

# We rank customers by expected incremental value rather than just their
# predicted churn probability, since the contribution margin differs
# between customers.

# First check how many customers have a positive expected value.
retention_candidates |>
  summarise(
    total_customers = n(),
    positive_ev_customers = sum(expected_value > 0),
    non_positive_ev_customers = sum(expected_value <= 0)
  )

# Only contact customers with a positive expected value.
# If more than 100 customers have a positive expected value, we select
# the 100 customers with the highest expected value.
# If fewer than 100 customers have a positive expected value, we do not
# use the full capacity, since contacting additional customers would
# reduce the total expected value.

retention_plan <-
  retention_candidates |>
  filter(expected_value > 0) |>
  slice_head(n = retention_capacity) |>
  mutate(rank = row_number()) |>
  select(rank, everything())

# Display the customers selected for the retention plan.
retention_plan |>
  print(n = Inf)

# Check that the retention plan meets both business constraints.
stopifnot(
  nrow(retention_plan) <= retention_capacity,
  all(retention_plan$expected_value > 0)
)


##### 5.3 Financial impact of the retention plan -------------------------------------------

# We calculate the total expected incremental value of our recommendation.
# We also calculate the expected number of churners among the selected
# customers and how many of them we expect to retain.

retention_summary <-
  retention_plan |>
  summarise(
    customers_contacted = n(),
    unused_capacity = retention_capacity - n(),
    expected_churners = sum(.pred_churned),
    expected_customers_retained = sum(expected_retention_probability),
    expected_gross_value = sum(expected_gross_value),
    total_retention_cost = n() * retention_cost,
    total_expected_value = sum(expected_value)
  )

retention_summary |>
  print(width = Inf)

# The expected gross value is the estimated additional contribution margin
# generated by preventing churn.
# Subtracting the total cost of the retention efforts gives us the total
# expected incremental value of the plan.

# Expected net return relative to the cost of the retention efforts.
retention_summary |>
  mutate(
    expected_roi = if_else(
      total_retention_cost > 0,
      total_expected_value / total_retention_cost * 100,
      NA_real_
    )
  )


##### 5.4 Comparison of targeting strategies ----------------------------------------------

# In the previous parts we assessed how well the models identify customers
# with the highest probability of churn. However, identifying the customers
# most likely to churn does not necessarily maximize the financial value
# of the retention plan.

# We compare three strategies using the same number of contacted customers:
# 1. Targeting based on expected incremental value.
# 2. Targeting based on predicted churn probability.
# 3. Random targeting.

n_contact <- nrow(retention_plan)

# Select the same number of customers based only on churn probability.
probability_plan <-
  retention_candidates |>
  arrange(desc(.pred_churned), id) |>
  slice_head(n = n_contact)

# For random targeting, the expected value is the average expected value
# across all customers multiplied by the number of customers contacted.
# We calculate this directly rather than drawing a random sample.

retention_comparison <-
  tibble(
    strategy = c(
      "Expected value targeting",
      "Churn probability targeting",
      "Random targeting"
    ),
    customers_contacted = n_contact,
    total_expected_value = c(
      sum(retention_plan$expected_value),
      sum(probability_plan$expected_value),
      n_contact * mean(retention_candidates$expected_value)
    )
  )

retention_comparison

# Additional expected value generated by including the contribution
# margin in the ranking instead of ranking by churn probability alone.

sum(retention_plan$expected_value) -
  sum(probability_plan$expected_value)

# The other two strategies are benchmarks. They may include customers
# with a negative expected value and are not necessarily feasible
# recommendations under the conditions of the assignment.


##### 5.5 Visualize the expected value of the retention plan -------------------------------

# Similar to the gain and lift curves, we look at how the result changes
# as we increase the number of customers contacted.
# Here we use cumulative expected incremental value instead of gain.

# Expected value targeting
ev_curve <-
  retention_candidates |>
  arrange(desc(expected_value), id) |>
  slice_head(n = retention_capacity) |>
  mutate(
    customers_contacted = row_number(),
    cumulative_ev = cumsum(expected_value),
    strategy = "Expected value targeting"
  ) |>
  select(customers_contacted, cumulative_ev, strategy)

# Churn probability targeting
probability_curve <-
  retention_candidates |>
  arrange(desc(.pred_churned), id) |>
  slice_head(n = retention_capacity) |>
  mutate(
    customers_contacted = row_number(),
    cumulative_ev = cumsum(expected_value),
    strategy = "Churn probability targeting"
  ) |>
  select(customers_contacted, cumulative_ev, strategy)

# Expected result of random targeting
random_curve <-
  tibble(
    customers_contacted = seq_len(
      min(retention_capacity, nrow(retention_candidates))
    ),
    cumulative_ev =
      customers_contacted * mean(retention_candidates$expected_value),
    strategy = "Random targeting"
  )

# Add the starting point: zero contacts generate zero incremental value.

retention_curve <-
  bind_rows(
    tibble(
      customers_contacted = 0,
      cumulative_ev = 0,
      strategy = c(
        "Expected value targeting",
        "Churn probability targeting",
        "Random targeting"
      )
    ),
    ev_curve,
    probability_curve,
    random_curve
  ) |>
  arrange(strategy, customers_contacted)

# Plot the cumulative expected incremental value for each strategy.
# The dotted vertical line shows the recommended number of contacts.
# The horizontal dashed line represents the break-even point.

retention_curve_plot <-
  ggplot(
    retention_curve,
    aes(
      x = customers_contacted,
      y = cumulative_ev / 1000,
      colour = strategy
    )
  ) +
  geom_line(linewidth = 1) +
  geom_hline(yintercept = 0, linetype = "dashed") +
  geom_vline(
    xintercept = n_contact,
    linetype = "dotted"
  ) +
  geom_point(
    data = retention_curve |>
      filter(
        strategy == "Expected value targeting",
        customers_contacted == n_contact
      ),
    size = 3
  ) +
  scale_colour_manual(
    values = c(
      "Expected value targeting" = pal[4],
      "Churn probability targeting" = pal[1],
      "Random targeting" = pal[5]
    )
  ) +
  labs(
    x = "Number of customers contacted",
    y = "Cumulative expected incremental value (EUR thousands)",
    colour = NULL,
    title = "Expected value of different retention strategies",
    subtitle = "2026 assessment set; dotted line: recommended number of contacts"
  ) +
  theme_bw() +
  theme(legend.position = "bottom")

print(retention_curve_plot)


##### 5.6 Sensitivity to retention effectiveness -------------------------------------------

# The 30% success rate is an assumption given in the assignment.
# In practice we do not know exactly how effective the retention efforts
# will be, so we check how the recommendation changes if the success
# rate is lower or higher than expected.

# We calculate the expected value again and select the best customers
# under each of the three scenarios.

retention_sensitivity <-
  map_dfr(
    c(0.20, 0.30, 0.40),
    function(success_rate) {
      
      scenario_plan <-
        retention_candidates |>
        mutate(
          expected_value =
            .pred_churned * value_if_retained * success_rate -
            retention_cost
        ) |>
        arrange(desc(expected_value), id) |>
        filter(expected_value > 0) |>
        slice_head(n = retention_capacity)
      
      scenario_plan |>
        summarise(
          retention_success_rate = success_rate,
          customers_contacted = n(),
          expected_customers_retained =
            sum(.pred_churned) * success_rate,
          total_retention_cost = n() * retention_cost,
          total_expected_value = sum(expected_value)
        )
    }
  )

retention_sensitivity |>
  print(width = Inf)

# The different success rates are hypothetical scenarios, not estimates
# obtained from the churn model. The purpose is to show how sensitive
# the financial recommendation is to this business assumption.


##### 5.7 Implementation in 2027 ----------------------------------------------------------

# The 2026 assessment set is used to demonstrate the retention planning
# procedure. The customers selected above are not the actual customers
# we recommend contacting in 2027.

# After the course, Fabapalooza should:
# 1. Retrain the finalized random forest workflow using all labelled
#    observations from 2016 through 2026.
# 2. Collect the predictor information for customers with 2027 contracts.
# 3. Use the retrained model to predict churn at the end of 2027.
# 4. Obtain updated estimates of the contribution margin if each customer
#    renews for 2028.
# 5. Calculate the expected incremental value of each retention effort.
# 6. Rank customers by expected value and contact up to 100 customers
#    with a positive expected value.

# Important limitations:
# The model predicts which customers are likely to churn, not which
# customers can be persuaded to stay. Some customers may churn because
# their business closes, in which case the retention effort may not help.

# The expected value calculation depends on the reliability of the
# predicted probabilities, the estimated contribution margins and the
# assumption that 30% of contacted churners can be retained.

# Customer characteristics and churn behaviour may also change over time.
# Fabapalooza should monitor model performance and probability calibration
# as new outcomes become available.

# A randomized experiment with a treatment and control group could help
# Fabapalooza estimate the actual effect of its retention efforts.

# The 2027 data are not available, so we do not generate actual 2027
# predictions or customer recommendations here.

