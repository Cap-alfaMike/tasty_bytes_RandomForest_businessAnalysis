#-----------------------------------------------------------------------
# TASTY BYTES - RECIPE TRAFFIC ANALYSIS
# FINAL VERSION - WITH INTERACTIVE PLOTLY GRAPHS
#-----------------------------------------------------------------------

# STEP 0: PACKAGE INSTALLATION AND LOADING
#-----------------------------------------------------------------------
# Function to install packages only if they are not already installed
install_if_missing <- function(pkg) {
  if (!requireNamespace(pkg, quietly = TRUE)) {
    install.packages(pkg)
  }
}
# List of necessary packages (added 'plotly' and 'htmlwidgets')
packages <- c("tidyverse", "rsample", "caret", "randomForest", "plotly", "htmlwidgets", "psych")
sapply(packages, install_if_missing)

# Load the libraries into the R session
library(tidyverse)
library(rsample)
library(caret)
library(randomForest)
library(plotly)
library(psych)

#-----------------------------------------------------------------------
# STEP 1: INITIAL DATA LOADING AND VALIDATION
#-----------------------------------------------------------------------
# Load the dataset from the CSV file
tryCatch({
  df <- read_csv("recipe_site_traffic_2212.csv")
}, error = function(e) {
  stop("Error: The file 'recipe_site_traffic_2212.csv' was not found.")
})

# 1.1: Inspect the initial structure
print("Initial dataframe structure (using glimpse for better visualization):")
print(glimpse(df))

# 1.2: EXPLICIT CHECK FOR MISSING VALUES (NAs) IN THE ORIGINAL DATASET
print("--- Checking for Missing Values (NA) in the Original Dataset ---")
print(paste("NAs in 'calories':",     sum(is.na(df[["calories"]]))))
print(paste("NAs in 'carbohydrate':", sum(is.na(df[["carbohydrate"]]))))
print(paste("NAs in 'sugar':",        sum(is.na(df[["sugar"]]))))
print(paste("NAs in 'protein':",      sum(is.na(df[["protein"]]))))
print(paste("NAs in 'servings':",     sum(is.na(df[["servings"]]))))
print(paste("NAs in 'category':",     sum(is.na(df[["category"]]))))
print(paste("NAs in 'high_traffic':", sum(is.na(df[["high_traffic"]]))))
print("-------------------------------------------------------------")

# 1.3: Clean and convert the 'servings' column to numeric type
df$servings <- as.numeric(gsub(" as a snack", "", df$servings))
print("'servings' column cleaned and converted to numeric.")

#-----------------------------------------------------------------------
# STEP 2: DATA CLEANING AND TRANSFORMATION
#-----------------------------------------------------------------------

# 2.1: CREATE THE BINARY TARGET VARIABLE
# The business assumption is that NA in 'high_traffic' means 'Low' traffic
df_transformed <- df %>%
  mutate(high_traffic = ifelse(is.na(high_traffic), "Low", high_traffic))

print("'high_traffic' variable transformed. Class count before cleaning predictors:")
print(table(df_transformed$high_traffic))

# 2.2: REMOVE ROWS WITH MISSING DATA IN THE PREDICTOR VARIABLES
df_clean <- df_transformed %>%
  filter(
    !is.na(calories),
    !is.na(carbohydrate),
    !is.na(sugar),
    !is.na(protein),
    !is.na(servings)
  )

# 2.3: Convert categorical columns to the 'factor' type
df_clean$high_traffic <- as.factor(df_clean$high_traffic)
df_clean$category <- as.factor(df_clean$category)

#-----------------------------------------------------------------------
# STEP 3: POST-CLEANING VERIFICATION AND NUMERICAL EDA
#-----------------------------------------------------------------------
print("Traffic class count after final cleaning:")
print(table(df_clean$high_traffic))
print(paste("Number of rows ready for modeling:", nrow(df_clean)))
print("Summary of the clean dataframe ready for modeling (Numerical EDA):")
print(summary(df_clean))
print(describe(df_clean))

#-----------------------------------------------------------------------
# STEP 4: EXPLORATORY DATA ANALYSIS (INTERACTIVE VISUAL EDA)
#-----------------------------------------------------------------------
print("Generating interactive EDA plots. In a Notebook, these will render below.")

# 4.1: Histogram of Calories
p1_static <- ggplot(df_clean, aes(x = calories)) +
  geom_histogram(binwidth = 50, fill = "steelblue", color = "black") +
  labs(title = "Distribution of Calories in Recipes", x = "Calories", y = "Frequency") +
  theme_minimal()
p1_interactive <- ggplotly(p1_static)
print(p1_interactive)

# 4.2: Bar Chart of Categories
p2_static <- ggplot(df_clean, aes(y = fct_infreq(category), text = paste("Category:", category))) +
  geom_bar(fill = "skyblue", color = "black") +
  labs(title = "Frequency of Recipes by Category", y = "Category", x = "Number of Recipes") +
  theme_minimal()
p2_interactive <- ggplotly(p2_static, tooltip = "text")
print(p2_interactive)

# 4.3: Boxplot of Calories vs. Traffic
p3_static <- ggplot(df_clean, aes(x = high_traffic, y = calories, fill = high_traffic)) +
  geom_boxplot() +
  labs(title = "Distribution of Calories by Traffic Level", x = "Traffic Level", y = "Calories") +
  scale_fill_manual(values = c("Low" = "lightgreen", "High" = "salmon")) +
  theme_minimal()
p3_interactive <- ggplotly(p3_static)
print(p3_interactive)

print("EDA plots have been generated.")

#-----------------------------------------------------------------------
# STEP 5: MODEL DEVELOPMENT AND EVALUATION
#-----------------------------------------------------------------------
set.seed(42)

# 5.1: Split the data into training (80%) and testing (20%) sets
split_data <- initial_split(df_clean, prop = 0.8, strata = high_traffic)
train_data <- training(split_data)
test_data <- testing(split_data)

# 5.2: Baseline Model: Logistic Regression
model_baseline <- glm(high_traffic ~ calories + carbohydrate + sugar + protein + servings,
                      data = train_data, family = "binomial")
predictions_baseline_prob <- predict(model_baseline, newdata = test_data, type = "response")
predictions_baseline_class <- ifelse(predictions_baseline_prob > 0.5, "High", "Low")

# 5.3: Comparison Model: Random Forest
model_comparison <- randomForest(high_traffic ~ .,
                                 data = train_data %>% select(-recipe))
predictions_comparison <- predict(model_comparison, newdata = test_data)

# 5.4: Evaluate Model Performance
# Ensure the levels of all factors are in the same order ("Low", "High")
ordered_levels <- c("Low", "High")
predictions_baseline_class <- factor(predictions_baseline_class, levels = ordered_levels)
test_data$high_traffic <- factor(test_data$high_traffic, levels = ordered_levels)
predictions_comparison <- factor(predictions_comparison, levels = ordered_levels)

# Confusion Matrix for the Baseline Model
print("Evaluation of the Baseline Model (Logistic Regression):")
conf_matrix_baseline <- confusionMatrix(predictions_baseline_class, test_data$high_traffic, positive = "High")
print(conf_matrix_baseline)

# Confusion Matrix for the Comparison Model
print("Evaluation of the Comparison Model (Random Forest):")
conf_matrix_comparison <- confusionMatrix(predictions_comparison, test_data$high_traffic, positive = "High")
print(conf_matrix_comparison)

#-----------------------------------------------------------------------
# STEP 6: IDENTIFY WHICH EXISTING RECIPES WILL HAVE HIGH TRAFFIC
#-----------------------------------------------------------------------
print("--- Identifying High-Traffic Recipes in the Full Dataset ---")

# 1. Use the trained Random Forest model to predict traffic for ALL 895 clean recipes.
predictions_full_dataset <- predict(model_comparison, newdata = df_clean)

# 2. Create a new dataframe with the results for easy viewing.
recipe_predictions <- df_clean %>%
  mutate(predicted_traffic = predictions_full_dataset) %>%
  select(recipe, category, high_traffic, predicted_traffic)

# 3. Filter and display the final list of recommended recipes.
high_traffic_recipes <- recipe_predictions %>%
  filter(predicted_traffic == "High")

print("List of Recipes Predicted as HIGH TRAFFIC:")
print(head(high_traffic_recipes, 20))

print(paste("The model identified", nrow(high_traffic_recipes), "recipes (out of 895) with high traffic potential."))
print("--------------------------------------------------------------------")

#-----------------------------------------------------------------------
# STEP 7: ANALYZE THE CHARACTERISTICS OF POPULAR RECIPES
#-----------------------------------------------------------------------
print("--- Analyzing the Categories of Recipes Predicted as 'High' ---")

# 1. Count the frequency of each category within the list of high-traffic recipes
top_categories <- high_traffic_recipes %>%
  count(category, sort = TRUE, name = "number_of_recipes")

print("Count of 'High' recipes by category:")
print(top_categories)

# 2. Select the top 5 categories for the plot
top_5_categories_plot <- top_categories %>%
  head(5)

# 3. Create and save the interactive bar chart of the top 5 categories
plot_top5_static <- ggplot(top_5_categories_plot, aes(y = reorder(category, number_of_recipes), x = number_of_recipes,
                                               text = paste("Category:", category, "<br>Count:", number_of_recipes))) +
  geom_bar(stat = "identity", fill = "darkgreen") +
  labs(
    title = "Top 5 Categories with the Most Popular Recipes",
    subtitle = "According to the Random Forest model's predictions",
    y = "Category",
    x = "Number of Recipes Predicted as 'High'"
  ) +
  theme_minimal()

p4_interactive <- ggplotly(plot_top5_static, tooltip = "text")
print(p4_interactive)

print("Analysis of popular categories is complete.")
print("--------------------------------------------------------------------")


#-----------------------------------------------------------------------
# STEP 8: EXTRACTING BUSINESS INSIGHTS WITH FEATURE IMPORTANCE
#-----------------------------------------------------------------------
print("--- Calculating Feature Importance from the Random Forest Model ---")

# Calculate feature importance
importance_scores <- importance(model_comparison)
importance_df <- data.frame(
  Feature = rownames(importance_scores),
  Importance = importance_scores[, "MeanDecreaseGini"]
)

# Sort by importance
importance_df <- importance_df %>%
  arrange(desc(Importance))

print("Feature Importance Scores (Higher is Better):")
print(importance_df)

# Create the static ggplot object
feature_importance_static <- ggplot(importance_df, aes(x = reorder(Feature, Importance), y = Importance,
                                                 text = paste("Feature:", Feature, "<br>Importance:", round(Importance, 2)))) +
  geom_bar(stat = "identity", fill = "chocolate") +
  coord_flip() +
  labs(
    title = "Key Drivers of Recipe Popularity",
    subtitle = "Feature importance from the Random Forest model",
    x = "Feature",
    y = "Importance Score (Mean Decrease in Gini)"
  ) +
  theme_minimal()

# Convert the ggplot object to an interactive plotly object
feature_importance_interactive <- ggplotly(feature_importance_static, tooltip = "text")

# Print the interactive plot
print(feature_importance_interactive)

print("Interactive feature importance plot generated.")
print("--------------------------------------------------------------------")