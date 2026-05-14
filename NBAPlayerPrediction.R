## ============================================================ ##
##  SS 4850B / SS 9850 – Final Project                          ##
##  Predicting Playoff Performance of Underrepresented          ##
##  NBA Players Using Clustering and Weighted Statistical        ##
##  Learning                                                     ##
## ============================================================ ##

## ============================================================ ##
## SECTION 1: Load Libraries and Datasets                       ##
## ============================================================ ##

library(readr)
library(dplyr)
library(tidyr)
library(purrr)
library(zoo)           # rollapply (rolling windows)
library(glmnet)        # LASSO regression
library(randomForest)  # Random forest
library(Metrics)       # mae(), rmse()
library(ggplot2)

# PlayerStats: basic counting stats (game-level)
# AdvStats: advanced metrics (available for 2025/26 season only)

PlayerStats <- read_csv("~/Downloads/PlayerStatistics.csv")
AdvStats    <- read_csv("~/Downloads/PlayerStatisticsAdvanced.csv")


## ============================================================ ##
## SECTION 2: Data Cleaning                                     ##
## ============================================================ ##

## --- 2.1 Convert dates to Y-M-D H:M:S format ---

PlayerStats$gameDateTimeEst <- as.POSIXct(PlayerStats$gameDateTimeEst,
                                          format = "%Y-%m-%d %H:%M:%S")
AdvStats$gameDateTimeEst    <- as.POSIXct(AdvStats$gameDateTimeEst,
                                          format = "%Y-%m-%d %H:%M:%S")

## --- 2.2 Filter PlayerStats to 2021 onward ---
# Recent data better reflects current style of play as basketball evolves

PlayerStats <- PlayerStats[PlayerStats$gameDateTimeEst >=
                             as.POSIXct("2021-01-01 00:00:00"), ]

## --- 2.3 Filter AdvStats to 2025/26 regular season only ---
# AdvStats is used solely to supply usgPct for the current-season feature.

AdvStats <- AdvStats[AdvStats$gameDateTimeEst >=
                       as.POSIXct("2025-10-20 00:00:00"), ]

## --- 2.4 Remove unwanted game types ---
# Preseason, All-Star Game provide no meaningful insight
remove_types <- c("Preseason", "Pre Season", "All-Star Game", "in-season-knockout")
PlayerStats  <- PlayerStats[!PlayerStats$gameType %in% remove_types, ]

## --- 2.5 Relabel game types ---
# Play-in Tournament -> Playoffs (feeds directly into bracket)
# All NBA Cup variants -> Regular Season (count to regular season standings)

PlayerStats$gameType[PlayerStats$gameType == "Play-in Tournament"] <- "Playoffs"
PlayerStats$gameType[PlayerStats$gameType %in%
                       c("Emirates NBA Cup", "NBA Cup", "NBA Emirates Cup")] <- "Regular Season"

## --- 2.6 Create NBA season variable ---
# NBA seasons span two calendar years; we label each season by the year it ends.
# e.g., games from Oct 2025 - Jun 2026 -> season = 2026
# Kept as numeric integer throughout to allow arithmetic comparisons.

PlayerStats$season <- ifelse(
  as.integer(format(PlayerStats$gameDateTimeEst, "%m")) >= 10,
  as.integer(format(PlayerStats$gameDateTimeEst, "%Y")) + 1,
  as.integer(format(PlayerStats$gameDateTimeEst, "%Y"))
)

## --- 2.7 Convert numMinutes from "MM:SS" string to numeric minutes ---

PlayerStats <- PlayerStats %>%
  mutate(
    numMinutes = case_when(
      grepl(":", numMinutes) ~ {
        parts <- strsplit(numMinutes, ":")
        sapply(parts, function(p) as.numeric(p[1]) + as.numeric(p[2]) / 60)
      },
      TRUE ~ suppressWarnings(as.numeric(numMinutes))
    )
  )

## --- 2.8 Derive game-level true shooting percentage ---
# tsPct measures a players scoring efficiency; not in PlayerStats directly. 
# Standard formula: tsPct = PTS / (2 * (FGA + 0.44 * FTA)).
# Computing this at the game level ensures it is available as a rolling
# feature across all seasons, not just 2025/26.

PlayerStats <- PlayerStats %>%
  mutate(
    tsPct_derived = ifelse(
      (fieldGoalsAttempted + 0.44 * freeThrowsAttempted) > 0,
      points / (2 * (fieldGoalsAttempted + 0.44 * freeThrowsAttempted)),
      NA_real_
    )
  )

## --- 2.9 Merge AdvStats (2025/26 usgPct only) ---
# gameId is character in PlayerStats and double in AdvStats; coerce before joining.

AdvStats_slim <- AdvStats %>%
  mutate(gameId = as.character(gameId)) %>%
  select(personId, gameId, usgPct, tsPct, netRating, pie) %>%
  filter(!is.na(usgPct))

PlayerStats <- PlayerStats %>%
  left_join(AdvStats_slim, by = c("personId", "gameId"))

## --- 2.10 Sort by player and date ---
# Critical for all rolling/lag operations below.

PlayerStats <- PlayerStats %>%
  arrange(personId, gameDateTimeEst)

## --- Section 2 guard ---
stopifnot(
  "season column missing - re-run Section 2.6" = "season" %in% names(PlayerStats),
  "numMinutes is not numeric - re-run Section 2.7" = is.numeric(PlayerStats$numMinutes)
)


## ============================================================ ##
## SECTION 3: Clustering - Define Target Population             ##
## ============================================================ ##

# We use K-means clustering on current-season (2025/26) player statistics
# to identify player archetypes objectively. This avoids subjectively
# hand-picking "role players" by name or reputation.
# The resulting cluster labels are then used to restrict the supervised
# analysis to underrepresented (non-star) players.

## --- 3.1 Build season-level player summaries ---

player_season_summary <- PlayerStats %>%
  filter(numMinutes > 0) %>%
  group_by(personId, season) %>%
  summarise(
    firstName    = first(firstName),
    lastName     = first(lastName),
    games_played = n(),
    avg_minutes  = mean(numMinutes,    na.rm = TRUE),
    avg_points   = mean(points,        na.rm = TRUE),
    avg_assists  = mean(assists,       na.rm = TRUE),
    avg_rebounds = mean(reboundsTotal, na.rm = TRUE),
    avg_steals   = mean(steals,        na.rm = TRUE),
    avg_blocks   = mean(blocks,        na.rm = TRUE),
    total_points = sum(points,               na.rm = TRUE),
    total_fga    = sum(fieldGoalsAttempted,  na.rm = TRUE),
    total_fta    = sum(freeThrowsAttempted,  na.rm = TRUE),
    ts_pct = ifelse(
      (total_fga + 0.44 * total_fta) > 0,
      total_points / (2 * (total_fga + 0.44 * total_fta)),
      NA_real_
    ),
    .groups = "drop"
  ) %>%
  mutate(player_name = paste(firstName, lastName))

## --- 3.2 Restrict to players active in the current season ---

current_season <- max(PlayerStats$season, na.rm = TRUE)  # 2026

active_players <- PlayerStats %>%
  filter(season == current_season) %>%
  distinct(personId)

player_season_summary <- player_season_summary %>%
  filter(personId %in% active_players$personId)

## --- 3.3 Remove small-sample players ---
# Players with fewer than 15 games produce unstable season averages.

player_season_summary <- player_season_summary %>%
  filter(games_played >= 15)

## --- 3.4 Select and standardize clustering variables ---

clustering_data <- player_season_summary %>%
  filter(season == current_season) %>%
  select(personId, player_name, season,
         avg_minutes, avg_points, avg_assists, avg_rebounds, ts_pct) %>%
  filter(
    is.finite(avg_minutes), is.finite(avg_points),
    is.finite(avg_assists), is.finite(avg_rebounds),
    is.finite(ts_pct)
  )

clustering_vars   <- clustering_data %>%
  select(avg_minutes, avg_points, avg_assists, avg_rebounds, ts_pct)

clustering_scaled <- scale(clustering_vars)

## --- 3.5 Choose K using the elbow method ---

set.seed(123)
wss <- numeric(10)
for (k in 1:10) {
  kmeans_fit <- kmeans(clustering_scaled, centers = k, nstart = 25)
  wss[k]     <- kmeans_fit$tot.withinss
}

wss_df <- data.frame(k = 1:10, wss = wss)

p_elbow <- ggplot(wss_df, aes(x = k, y = wss)) +
  geom_line() +
  geom_point(size = 2) +
  labs(
    title = "Elbow Method - K-Means Clustering",
    x     = "Number of Clusters (K)",
    y     = "Within-Cluster Sum of Squares"
  ) +
  theme_minimal(base_size = 12)

print(p_elbow)

## --- 3.6 Fit K-means with K = 5 ---
# Five clusters aligns with the expected basketball archetypes:
# superstars, high-usage starters, two-way role players, bench contributors,
# and low-minute depth players.

set.seed(123)
kmeans_result <- kmeans(
  clustering_scaled,
  centers  = 5,
  nstart   = 50,
  iter.max = 100
)

clustering_data$cluster <- as.factor(kmeans_result$cluster)

## --- 3.7 Interpret clusters ---

cluster_summary <- clustering_data %>%
  group_by(cluster) %>%
  summarise(
    count    = n(),
    minutes  = round(mean(avg_minutes),  2),
    points   = round(mean(avg_points),   2),
    assists  = round(mean(avg_assists),  2),
    rebounds = round(mean(avg_rebounds), 2),
    ts       = round(mean(ts_pct),       3),
    .groups  = "drop"
  ) %>%
  arrange(desc(minutes))

cat("\n===== Cluster Summary (ordered by avg minutes) =====\n")
print(cluster_summary)

## --- 3.8 View sample players per cluster ---

cat("\n===== Sample Players by Cluster =====\n")
clustering_data %>%
  arrange(cluster, desc(avg_minutes)) %>%
  select(cluster, player_name, avg_minutes, avg_points, avg_assists,
         avg_rebounds, ts_pct) %>%
  group_by(cluster) %>%
  slice_head(n = 5) %>%
  print(n = 30)

## --- 3.9 PCA visualization ---

pca_result       <- prcomp(clustering_scaled)
pca_data         <- as.data.frame(pca_result$x)
pca_data$cluster <- clustering_data$cluster

p_pca <- ggplot(pca_data, aes(x = PC1, y = PC2, colour = cluster)) +
  geom_point(alpha = 0.7, size = 2) +
  labs(
    title  = "PCA Plot of Player Clusters (2025/26 Season)",
    x      = "Principal Component 1",
    y      = "Principal Component 2",
    colour = "Cluster"
  ) +
  theme_minimal(base_size = 12)

print(p_pca)

## --- 3.10 Define underrepresented (non-star) players ---
# Based on results, we chose 2, 3, and 4 as our clusters of interest
# This selection provides large enough sample size while maintaining a wide-
# range of underrepresented players

role_player_clusters <- c(2, 3, 4)

underrepresented_players <- clustering_data %>%
  filter(cluster %in% role_player_clusters)

cat("\n===== Underrepresented Players (n =", nrow(underrepresented_players), ") =====\n")
print(underrepresented_players %>%
        arrange(desc(avg_minutes)) %>%
        select(cluster, player_name, avg_minutes, avg_points, avg_assists, avg_rebounds))

## --- 3.11 Join cluster labels back to player_season_summary ---

player_season_summary <- player_season_summary %>%
  left_join(
    clustering_data %>% select(personId, season, cluster),
    by = c("personId", "season")
  )

## --- 3.12 Cluster interpretation helper table ---

cluster_interpretation <- clustering_data %>%
  group_by(cluster) %>%
  summarise(
    n_players      = n(),
    avg_minutes    = round(mean(avg_minutes), 2),
    avg_points     = round(mean(avg_points), 2),
    avg_assists    = round(mean(avg_assists), 2),
    avg_rebounds   = round(mean(avg_rebounds), 2),
    avg_ts         = round(mean(ts_pct), 3),
    min_minutes    = round(min(avg_minutes), 2),
    max_minutes    = round(max(avg_minutes), 2),
    min_points     = round(min(avg_points), 2),
    max_points     = round(max(avg_points), 2),
    .groups = "drop"
  ) %>%
  arrange(desc(avg_minutes))

cat("\n===== Cluster Interpretation Table =====\n")
print(cluster_interpretation)

## ============================================================ ##
## SECTION 4: Exploratory Data Analysis                        ##
## ============================================================ ##

## --- 4.1 Outcome distributions for role players only ---
# Showcase typical counts for big 5 stats of interest

eda_role_players <- PlayerStats %>%
  left_join(clustering_data %>% select(personId, cluster), by = "personId") %>%
  filter(cluster %in% role_player_clusters, numMinutes > 0)

eda_long <- eda_role_players %>%
  select(points, reboundsTotal, assists, steals, blocks) %>%
  pivot_longer(cols = everything(),
               names_to = "stat",
               values_to = "value")

p_dist <- ggplot(eda_long, aes(x = value)) +
  geom_histogram(bins = 30, fill = "#2171b5", color = "white", alpha = 0.8) +
  facet_wrap(~ stat, scales = "free") +
  labs(
    title = "Distributions of Role Player Box Score Outcomes",
    x = "Value",
    y = "Count"
  ) +
  theme_minimal(base_size = 12)

print(p_dist)

## --- 4.2 Regular season vs playoffs comparison for role players ---
# Exploring how average point totals differ from regular season to playoffs
eda_rs_po <- eda_role_players %>%
  filter(gameType %in% c("Regular Season", "Playoffs")) %>%
  select(gameType, points, reboundsTotal, assists, steals, blocks) %>%
  pivot_longer(cols = c(points, reboundsTotal, assists, steals, blocks),
               names_to = "stat",
               values_to = "value")

p_rs_po <- ggplot(eda_rs_po, aes(x = gameType, y = value, fill = gameType)) +
  geom_boxplot(alpha = 0.7, outlier.alpha = 0.2) +
  facet_wrap(~ stat, scales = "free_y") +
  labs(
    title = "Regular Season vs Playoff Performance for Role Players",
    x = NULL,
    y = "Game Value"
  ) +
  theme_minimal(base_size = 12) +
  theme(legend.position = "none")

print(p_rs_po)

## --- 4.3 Minutes distribution by cluster ---
# Average minutes played is key for differentiating stars from 'underrepresented'
# players; interested in players who play lower minutes per game on average
# (as shown by clusters 2 and 3)
p_minutes_cluster <- clustering_data %>%
  ggplot(aes(x = cluster, y = avg_minutes, fill = cluster)) +
  geom_boxplot(alpha = 0.8) +
  labs(
    title = "Average Minutes by Cluster",
    x = "Cluster",
    y = "Average Minutes"
  ) +
  theme_minimal(base_size = 12) +
  theme(legend.position = "none")

print(p_minutes_cluster)

## --- 4.4 Points by cluster ---
# Players who contribute less offensively are also of interest
p_points_cluster <- clustering_data %>%
  ggplot(aes(x = cluster, y = avg_points, fill = cluster)) +
  geom_boxplot(alpha = 0.8) +
  labs(
    title = "Average Points by Cluster",
    x = "Cluster",
    y = "Average Points"
  ) +
  theme_minimal(base_size = 12) +
  theme(legend.position = "none")

print(p_points_cluster)

## --- 4.5 Correlation heatmap for important season-level variables ---
# Intuitively, the players who play more are the ones who score more
corr_df <- player_season_summary %>%
  filter(season == current_season) %>%
  select(avg_minutes, avg_points, avg_assists, avg_rebounds, avg_steals, avg_blocks, ts_pct) %>%
  drop_na()

corr_mat <- cor(corr_df)

corr_long <- as.data.frame(as.table(corr_mat))
names(corr_long) <- c("Var1", "Var2", "Correlation")

p_corr <- ggplot(corr_long, aes(x = Var1, y = Var2, fill = Correlation)) +
  geom_tile() +
  geom_text(aes(label = round(Correlation, 2)), size = 3) +
  scale_fill_gradient2(low = "darkred", mid = "white", high = "darkblue", midpoint = 0) +
  labs(
    title = "Correlation Heatmap of Season-Level Player Features",
    x = NULL,
    y = NULL
  ) +
  theme_minimal(base_size = 12) +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))

print(p_corr)

## --- 4.6 Summary table: Regular season vs playoffs for role players ---
# Showcases the drop-off in offense from regular season to playoffs; games
# become more defensive
eda_summary_table <- eda_role_players %>%
  filter(gameType %in% c("Regular Season", "Playoffs")) %>%
  group_by(gameType) %>%
  summarise(
    mean_points   = round(mean(points, na.rm = TRUE), 2),
    sd_points     = round(sd(points, na.rm = TRUE), 2),
    mean_reb      = round(mean(reboundsTotal, na.rm = TRUE), 2),
    sd_reb        = round(sd(reboundsTotal, na.rm = TRUE), 2),
    mean_ast      = round(mean(assists, na.rm = TRUE), 2),
    sd_ast        = round(sd(assists, na.rm = TRUE), 2),
    mean_stl      = round(mean(steals, na.rm = TRUE), 2),
    mean_blk      = round(mean(blocks, na.rm = TRUE), 2),
    .groups = "drop"
  )

cat("\n===== EDA Summary Table: Role Players, RS vs Playoffs =====\n")
print(eda_summary_table)

## ============================================================ ##
## SECTION 4: Feature Engineering                               ##
## ============================================================ ##

# *** IMPORTANT - No data leakage ***
# For every playoff game row, predictors must only use information
# available BEFORE that game was played. All rolling/lag operations
# enforce this via lag().

## --- 4.1 Rolling averages across all game types (RS + playoffs) ---

PlayerStats <- PlayerStats %>%
  filter(numMinutes > 0) %>%
  group_by(personId) %>%
  mutate(
    last5_pts   = lag(rollapply(points,        5, mean, fill = NA, align = "right")),
    last5_reb   = lag(rollapply(reboundsTotal, 5, mean, fill = NA, align = "right")),
    last5_ast   = lag(rollapply(assists,       5, mean, fill = NA, align = "right")),
    last5_stl   = lag(rollapply(steals,        5, mean, fill = NA, align = "right")),
    last5_blk   = lag(rollapply(blocks,        5, mean, fill = NA, align = "right")),
    last5_min   = lag(rollapply(numMinutes,    5, mean, fill = NA, align = "right")),
    last10_min  = lag(rollapply(numMinutes,   10, mean, fill = NA, align = "right")),
    last5_tsPct = lag(rollapply(tsPct_derived, 5, mean, fill = NA, align = "right"))
  ) %>%
  ungroup()

## --- 4.2 Current regular-season averages per player-season ---

RS_games <- PlayerStats %>% filter(gameType == "Regular Season")

RS_season_avg <- RS_games %>%
  filter(numMinutes > 0) %>%
  group_by(personId, season) %>%
  summarise(
    rs_pts   = mean(points,        na.rm = TRUE),
    rs_reb   = mean(reboundsTotal, na.rm = TRUE),
    rs_ast   = mean(assists,       na.rm = TRUE),
    rs_stl   = mean(steals,        na.rm = TRUE),
    rs_blk   = mean(blocks,        na.rm = TRUE),
    rs_min   = mean(numMinutes,    na.rm = TRUE),
    rs_tsPct = mean(tsPct_derived, na.rm = TRUE),
    rs_games = n(),
    .groups  = "drop"
  )

## --- 4.3 Current-season usage rate (2025/26 only, from AdvStats) ---

usgPct_season <- PlayerStats %>%
  filter(!is.na(usgPct), season == 2026) %>%
  group_by(personId) %>%
  summarise(avg_usgPct = mean(usgPct, na.rm = TRUE), .groups = "drop")

## --- 4.4 Prior career playoff averages per player-season ---

PO_games <- PlayerStats %>% filter(gameType == "Playoffs")

PO_season_summary <- PO_games %>%
  filter(numMinutes > 0) %>%
  group_by(personId, season) %>%
  summarise(
    po_games = n(),
    po_pts   = mean(points,        na.rm = TRUE),
    po_reb   = mean(reboundsTotal, na.rm = TRUE),
    po_ast   = mean(assists,       na.rm = TRUE),
    po_stl   = mean(steals,        na.rm = TRUE),
    po_blk   = mean(blocks,        na.rm = TRUE),
    .groups  = "drop"
  )

prior_po_avg <- PO_season_summary %>%
  arrange(personId, season) %>%
  group_by(personId) %>%
  mutate(
    career_po_games = cumsum(lag(po_games, default = 0)),
    career_po_pts   = cumsum(lag(po_pts * po_games, default = 0)) /
      pmax(cumsum(lag(po_games, default = 0)), 1),
    career_po_reb   = cumsum(lag(po_reb * po_games, default = 0)) /
      pmax(cumsum(lag(po_games, default = 0)), 1),
    career_po_ast   = cumsum(lag(po_ast * po_games, default = 0)) /
      pmax(cumsum(lag(po_games, default = 0)), 1),
    career_po_stl   = cumsum(lag(po_stl * po_games, default = 0)) /
      pmax(cumsum(lag(po_games, default = 0)), 1),
    career_po_blk   = cumsum(lag(po_blk * po_games, default = 0)) /
      pmax(cumsum(lag(po_games, default = 0)), 1)
  ) %>%
  ungroup() %>%
  mutate(across(starts_with("career_po_") & !matches("career_po_games"),
                ~ ifelse(career_po_games == 0, NA_real_, .))) %>%
  select(personId, season, career_po_games, career_po_pts, career_po_reb,
         career_po_ast, career_po_stl, career_po_blk)

## --- 4.5 Playoff vs. regular season delta ---
# Captures whether a player historically over- or under-performs in the
# playoffs relative to their regular season baseline.

delta_features <- prior_po_avg %>%
  inner_join(RS_season_avg, by = c("personId", "season")) %>%
  mutate(
    delta_pts = career_po_pts - rs_pts,
    delta_reb = career_po_reb - rs_reb,
    delta_ast = career_po_ast - rs_ast
  ) %>%
  select(personId, season, delta_pts, delta_reb, delta_ast)

## --- 4.6 Opponent defensive profile ---
# Three opponent features targeted specifically at how a team defends
# role players, rather than overall defensive rating:
#
# opp_role_pts_allowed: points allowed per game to role player cluster members
# opp_role_reb_allowed: rebounds allowed per game to role player cluster members
# opp_role_ast_allowed: assists allowed per game to role player cluster members
# opp_pace: proxy for game pace (more possessions = more counting stat opportunities)

role_player_ids_vec <- underrepresented_players$personId

opp_role_defense <- PlayerStats %>%
  filter(gameType == "Regular Season",
         personId %in% role_player_ids_vec) %>%
  group_by(opponentteamName, season) %>%
  summarise(
    opp_role_pts_allowed = mean(points,        na.rm = TRUE),
    opp_role_reb_allowed = mean(reboundsTotal, na.rm = TRUE),
    opp_role_ast_allowed = mean(assists,       na.rm = TRUE),
    .groups = "drop"
  )

opp_pace <- PlayerStats %>%
  filter(gameType == "Regular Season") %>%
  group_by(opponentteamName, season) %>%
  summarise(
    opp_pace = mean(points, na.rm = TRUE),
    .groups  = "drop"
  )

opponent_profile <- opp_role_defense %>%
  left_join(opp_pace, by = c("opponentteamName", "season"))

# League average opponent profile (used as fallback for missing matchups)
league_avg_opp <- PlayerStats %>%
  filter(gameType == "Regular Season",
         personId %in% role_player_ids_vec) %>%
  summarise(
    opp_role_pts_allowed = mean(points,        na.rm = TRUE),
    opp_role_reb_allowed = mean(reboundsTotal, na.rm = TRUE),
    opp_role_ast_allowed = mean(assists,       na.rm = TRUE),
    opp_pace             = mean(points,        na.rm = TRUE)
  )


## ============================================================ ##
## SECTION 5: Build Modeling Dataset                            ##
## ============================================================ ##

# Unit of analysis: one row = one player in one playoff game.

model_data <- PO_games %>%
  select(personId, firstName, lastName, gameId, gameDateTimeEst, season,
         playerteamName, opponentteamName, home, win,
         points, reboundsTotal, assists, steals, blocks,
         last5_pts, last5_reb, last5_ast, last5_stl, last5_blk,
         last5_min, last10_min, last5_tsPct) %>%
  left_join(RS_season_avg,     by = c("personId", "season")) %>%
  left_join(prior_po_avg,      by = c("personId", "season")) %>%
  left_join(delta_features,    by = c("personId", "season")) %>%
  left_join(usgPct_season,     by = "personId") %>%
  left_join(opponent_profile,  by = c("opponentteamName", "season"))

## --- 5.1 Attach cluster labels ---
# Clusters are defined on 2025/26 data. We join by personId only so each
# player's current-season archetype is applied to all their historical rows.
# Players not active in 2025/26 get NA and are dropped by drop_na() later.

cluster_labels <- clustering_data %>% select(personId, cluster)

model_data <- model_data %>%
  left_join(cluster_labels, by = "personId")

cat("Players with cluster assignment:", sum(!is.na(model_data$cluster)), "\n")
cat("Players without (not in current season):", sum(is.na(model_data$cluster)), "\n")

## --- 5.2 Filter to underrepresented player clusters ---
# *** UPDATE role_player_clusters after interpreting cluster_summary ***

model_data_rp <- model_data %>%
  filter(cluster %in% role_player_clusters)

cat("Role player playoff game rows:", nrow(model_data_rp), "\n")


## ============================================================ ##
## SECTION 6: Train / Test Split                                ##
## ============================================================ ##

# Test set:     2025 playoffs (held out for evaluation)
# Training set: 2021-2024 playoff games + 2021-2024 regular season games
#               for the same role-player cluster members

## --- 6.1 Identify role players present in the modeling data ---

role_player_ids <- model_data_rp %>% distinct(personId)

## --- 6.2 Build regular season training rows ---

RS_train_rows <- RS_games %>%
  filter(season <= 2024) %>%
  semi_join(role_player_ids, by = "personId") %>%
  select(personId, firstName, lastName, gameId, gameDateTimeEst, season,
         playerteamName, opponentteamName, home, win,
         points, reboundsTotal, assists, steals, blocks,
         last5_pts, last5_reb, last5_ast, last5_stl, last5_blk,
         last5_min, last10_min, last5_tsPct) %>%
  left_join(RS_season_avg,    by = c("personId", "season")) %>%
  left_join(prior_po_avg,     by = c("personId", "season")) %>%
  left_join(delta_features,   by = c("personId", "season")) %>%
  left_join(usgPct_season,    by = "personId") %>%
  left_join(cluster_labels,   by = "personId") %>%
  left_join(opponent_profile, by = c("opponentteamName", "season")) %>%
  mutate(game_type_flag = "Regular Season")

## --- 6.3 Tag playoff training rows ---

PO_train_rows <- model_data_rp %>%
  filter(season <= 2024) %>%
  mutate(game_type_flag = "Playoffs")

## --- 6.4 Combine into one training set ---

train_data <- bind_rows(PO_train_rows, RS_train_rows)
test_data  <- model_data_rp %>% filter(season == 2025)

## --- 6.5 Define predictors and outcomes ---

pred_vars <- c(
  "last5_pts", "last5_reb", "last5_ast", "last5_stl", "last5_blk",
  "last5_min", "last10_min", "last5_tsPct",
  "rs_pts", "rs_reb", "rs_ast", "rs_stl", "rs_blk",
  "rs_min", "rs_tsPct", "rs_games",
  "career_po_games", "career_po_pts", "career_po_reb",
  "career_po_ast", "career_po_stl", "career_po_blk",
  "delta_pts", "delta_reb", "delta_ast",
  "home",
  "opp_role_pts_allowed",
  "opp_role_reb_allowed",
  "opp_role_ast_allowed",
  "opp_pace"
)

outcomes <- c("points", "reboundsTotal", "assists", "steals", "blocks")


## --- 6.6 Impute zeros for first-time playoff players ---
# career_po_* features are NA for players with no prior playoff history.
# Imputing 0 is appropriate: career_po_games = 0 is itself informative.

impute_zero_vars <- c("career_po_games", "career_po_pts", "career_po_reb",
                      "career_po_ast", "career_po_stl", "career_po_blk",
                      "delta_pts", "delta_reb", "delta_ast")

train_data <- train_data %>%
  mutate(across(all_of(impute_zero_vars), ~ replace_na(., 0)))

test_data <- test_data %>%
  mutate(across(all_of(impute_zero_vars), ~ replace_na(., 0)))

## --- 6.7 Impute league averages for missing opponent profiles ---

train_data <- train_data %>%
  mutate(
    opp_role_pts_allowed = replace_na(opp_role_pts_allowed,
                                      league_avg_opp$opp_role_pts_allowed),
    opp_role_reb_allowed = replace_na(opp_role_reb_allowed,
                                      league_avg_opp$opp_role_reb_allowed),
    opp_role_ast_allowed = replace_na(opp_role_ast_allowed,
                                      league_avg_opp$opp_role_ast_allowed),
    opp_pace             = replace_na(opp_pace, league_avg_opp$opp_pace)
  )

test_data <- test_data %>%
  mutate(
    opp_role_pts_allowed = replace_na(opp_role_pts_allowed,
                                      league_avg_opp$opp_role_pts_allowed),
    opp_role_reb_allowed = replace_na(opp_role_reb_allowed,
                                      league_avg_opp$opp_role_reb_allowed),
    opp_role_ast_allowed = replace_na(opp_role_ast_allowed,
                                      league_avg_opp$opp_role_ast_allowed),
    opp_pace             = replace_na(opp_pace, league_avg_opp$opp_pace)
  )

## --- 6.8 Build complete (no-NA) matrices and compute weights ---

train_complete <- train_data %>%
  select(all_of(c(pred_vars, outcomes, "season", "game_type_flag"))) %>%
  drop_na(all_of(c(pred_vars, outcomes)))

test_complete <- test_data %>%
  select(all_of(c(pred_vars, outcomes))) %>%
  drop_na()

cat("Training observations:", nrow(train_complete), "\n")
cat("  of which playoffs:  ",
    sum(train_complete$game_type_flag == "Playoffs"), "\n")
cat("  of which RS:        ",
    sum(train_complete$game_type_flag == "Regular Season"), "\n")
cat("Test observations:    ", nrow(test_complete), "\n")

# Two-dimensional weighting: game type x recency
# Playoff games outweigh RS games; more recent seasons outweigh older ones.
# Final weight = type_weight x recency_weight
#
#   2024 playoffs  -> 4.0   (2.0 type x 2.0 recency)
#   2024 RS        -> 2.0   (1.0 type x 2.0 recency)
#   2023 playoffs  -> 3.0   (2.0 type x 1.5 recency)
#   2023 RS        -> 1.5   (1.0 type x 1.5 recency)
#   2022 playoffs  -> 2.0   (2.0 type x 1.0 recency)
#   2022 RS        -> 1.0   (1.0 type x 1.0 recency)
#   2021 playoffs  -> 1.0   (2.0 type x 0.5 recency)
#   2021 RS        -> 0.5   (1.0 type x 0.5 recency)

train_weights <- train_complete %>%
  mutate(
    type_weight    = ifelse(game_type_flag == "Playoffs", 2.0, 1.0),
    recency_weight = case_when(
      season == 2024 ~ 2.0,
      season == 2023 ~ 1.5,
      season == 2022 ~ 1.0,
      TRUE           ~ 0.5
    ),
    obs_weight = type_weight * recency_weight
  ) %>%
  pull(obs_weight)

# Strip helper columns before passing to models
train_complete <- train_complete %>%
  select(all_of(c(pred_vars, outcomes)))


## ============================================================ ##
## SECTION 7: Predictive Models                                 ##
## ============================================================ ##

eval_model <- function(pred, actual, model_name, outcome_name) {
  data.frame(
    Model   = model_name,
    Outcome = outcome_name,
    RMSE    = round(rmse(actual, pred), 3),
    MAE     = round(mae(actual, pred),  3),
    R2      = round(1 - sum((actual - pred)^2) /
                      sum((actual - mean(actual))^2), 3)
  )
}

# Store fitted models for use in the prediction function (Section 9)
lasso_models  <- list()
rf_models     <- list()
results_list  <- list()
lasso_coefs   <- list()
rf_importance <- list()

for (outcome in outcomes) {
  
  cat("\n========================================\n")
  cat("Outcome:", outcome, "\n")
  cat("========================================\n")
  
  y_train <- train_complete[[outcome]]
  y_test  <- test_complete[[outcome]]
  X_train <- as.matrix(train_complete[, pred_vars])
  X_test  <- as.matrix(test_complete[,  pred_vars])
  
  ## -- Model 0: Baseline --
  # Predict using the player's current regular-season average.
  # Any real model should clearly outperform this benchmark.
  
  baseline_col <- switch(outcome,
                         "points"        = "rs_pts",
                         "reboundsTotal" = "rs_reb",
                         "assists"       = "rs_ast",
                         "steals"        = "rs_stl",
                         "blocks"        = "rs_blk"
  )
  
  pred_baseline <- test_complete[[baseline_col]]
  results_list[[length(results_list) + 1]] <- eval_model(pred_baseline, y_test,
                                                         "Baseline", outcome)
  cat("Baseline MAE:", round(mae(y_test, pred_baseline), 3), "\n")
  
  ## -- Model 1: LASSO --
  # L1-regularised linear regression. Lambda selected by 5-fold CV.
  # Automatically shrinks irrelevant predictors to exactly zero.
  
  set.seed(42)
  cv_lasso <- cv.glmnet(X_train, y_train, alpha = 1, nfolds = 5,
                        weights = train_weights)
  lasso_models[[outcome]] <- cv_lasso
  
  pred_lasso <- as.vector(predict(cv_lasso, newx = X_test, s = "lambda.min"))
  results_list[[length(results_list) + 1]] <- eval_model(pred_lasso, y_test,
                                                         "LASSO", outcome)
  cat("LASSO MAE:", round(mae(y_test, pred_lasso), 3), "\n")
  
  coef_mat <- coef(cv_lasso, s = "lambda.min")
  lasso_coefs[[outcome]] <- data.frame(
    variable = rownames(coef_mat),
    coef     = as.numeric(coef_mat)
  ) %>% filter(variable != "(Intercept)", coef != 0) %>%
    arrange(desc(abs(coef)))
  
  ## -- Model 2: Random Forest --
  # Ensemble of regression trees. Captures non-linear effects and
  # variable interactions. mtry = floor(p/3) is the regression default.
  
  set.seed(42)
  rf_model <- randomForest(x = X_train, y = y_train, ntree = 100,
                           mtry = floor(ncol(X_train) / 3), importance = TRUE)
  rf_models[[outcome]] <- rf_model
  
  pred_rf <- predict(rf_model, newdata = X_test)
  results_list[[length(results_list) + 1]] <- eval_model(pred_rf, y_test,
                                                         "Random Forest", outcome)
  cat("RF MAE:", round(mae(y_test, pred_rf), 3), "\n")
  
  imp <- importance(rf_model, type = 1)
  rf_importance[[outcome]] <- data.frame(
    variable   = rownames(imp),
    pct_IncMSE = imp[, 1],
    outcome    = outcome
  ) %>% arrange(desc(pct_IncMSE))
  
  cat("Top 5 RF predictors:\n")
  print(head(rf_importance[[outcome]][, c("variable", "pct_IncMSE")], 5))
}

## ============================================================ ##
## SECTION 7A: Sensitivity Analysis                             ##
## ============================================================ ##

# Compare weighted vs unweighted LASSO to assess whether recency/playoff
# weighting improves predictive performance.

sensitivity_results <- list()

for (outcome in outcomes) {
  
  y_train <- train_complete[[outcome]]
  y_test  <- test_complete[[outcome]]
  X_train <- as.matrix(train_complete[, pred_vars])
  X_test  <- as.matrix(test_complete[, pred_vars])
  
  ## Weighted LASSO
  set.seed(42)
  cv_lasso_weighted <- cv.glmnet(
    X_train, y_train,
    alpha = 1,
    nfolds = 5,
    weights = train_weights
  )
  
  pred_weighted <- as.vector(predict(cv_lasso_weighted, newx = X_test, s = "lambda.min"))
  
  ## Unweighted LASSO
  set.seed(42)
  cv_lasso_unweighted <- cv.glmnet(
    X_train, y_train,
    alpha = 1,
    nfolds = 5
  )
  
  pred_unweighted <- as.vector(predict(cv_lasso_unweighted, newx = X_test, s = "lambda.min"))
  
  sensitivity_results[[length(sensitivity_results) + 1]] <- data.frame(
    Outcome = outcome,
    Weighted_MAE   = round(mae(y_test, pred_weighted), 3),
    Unweighted_MAE = round(mae(y_test, pred_unweighted), 3),
    Weighted_RMSE   = round(rmse(y_test, pred_weighted), 3),
    Unweighted_RMSE = round(rmse(y_test, pred_unweighted), 3),
    Weighted_R2   = round(1 - sum((y_test - pred_weighted)^2) / sum((y_test - mean(y_test))^2), 3),
    Unweighted_R2 = round(1 - sum((y_test - pred_unweighted)^2) / sum((y_test - mean(y_test))^2), 3)
  )
}

sensitivity_table <- bind_rows(sensitivity_results)

cat("\n===== Sensitivity Analysis: Weighted vs Unweighted LASSO =====\n")
as.data.frame(sensitivity_table)



## ============================================================ ##
## SECTION 8: Results Summary and Diagnostics                   ##
## ============================================================ ##

## --- 8.1 Model comparison table ---

results_df <- do.call(rbind, results_list)

results_wide <- results_df %>%
  pivot_wider(
    names_from  = Model,
    values_from = c(RMSE, MAE, R2),
    names_glue  = "{Model}_{.value}"
  ) %>%
  select(Outcome,
         Baseline_MAE,         Baseline_RMSE,         Baseline_R2,
         LASSO_MAE,            LASSO_RMSE,            LASSO_R2,
         `Random Forest_MAE`,  `Random Forest_RMSE`,  `Random Forest_R2`)

cat("\n\n===== Model Comparison Table =====\n")
print(results_wide, width = Inf)



## --- 8.1B Improvement over baseline ---

improvement_table <- results_wide %>%
  mutate(
    LASSO_MAE_Improvement = round(Baseline_MAE - LASSO_MAE, 3),
    RF_MAE_Improvement    = round(Baseline_MAE - `Random Forest_MAE`, 3),
    LASSO_R2_Gain         = round(LASSO_R2 - Baseline_R2, 3),
    RF_R2_Gain            = round(`Random Forest_R2` - Baseline_R2, 3)
  ) %>%
  select(
    Outcome,
    LASSO_MAE_Improvement,
    RF_MAE_Improvement,
    LASSO_R2_Gain,
    RF_R2_Gain
  )

cat("\n===== Improvement Over Baseline =====\n")
print(improvement_table, width = Inf)

## --- 8.1C MAE comparison plot across models and outcomes ---

results_plot_df <- results_df %>%
  select(Model, Outcome, MAE)

p_mae_compare <- ggplot(results_plot_df, aes(x = Outcome, y = MAE, fill = Model)) +
  geom_col(position = "dodge") +
  labs(
    title = "MAE Comparison Across Models and Outcomes",
    x = "Outcome",
    y = "MAE"
  ) +
  theme_minimal(base_size = 12)

print(p_mae_compare)

## --- 8.2 Variable importance plot (Random Forest - points) ---

top_importance <- bind_rows(rf_importance) %>%
  group_by(outcome) %>%
  slice_max(pct_IncMSE, n = 10) %>%
  ungroup()

p_importance <- ggplot(
  top_importance %>% filter(outcome == "points"),
  aes(x = reorder(variable, pct_IncMSE), y = pct_IncMSE)
) +
  geom_col(fill = "#2171b5") +
  coord_flip() +
  labs(
    title    = "Random Forest Variable Importance - Points (Role Players)",
    subtitle = "% Increase in MSE when variable is permuted",
    x        = NULL,
    y        = "% IncMSE"
  ) +
  theme_minimal(base_size = 12)

print(p_importance)

## --- 8.3 Predicted vs. actual - LASSO, points ---

lasso_pts <- lasso_models[["points"]]
pred_pts_test <- as.vector(predict(lasso_pts,
                                   newx = as.matrix(test_complete[, pred_vars]),
                                   s    = "lambda.min"))

p_scatter <- ggplot(
  data.frame(actual = test_complete$points, predicted = pred_pts_test),
  aes(x = actual, y = predicted)
) +
  geom_point(alpha = 0.4, colour = "#2171b5") +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed", colour = "red") +
  labs(
    title    = "LASSO: Predicted vs. Actual Playoff Points (Role Players)",
    subtitle = "Test set - 2025 playoffs; dashed line = perfect prediction",
    x        = "Actual Points",
    y        = "Predicted Points"
  ) +
  theme_minimal(base_size = 12)

print(p_scatter)

## --- 8.4 Prediction error distribution ---

p_error <- ggplot(
  data.frame(error = pred_pts_test - test_complete$points),
  aes(x = error)
) +
  geom_histogram(binwidth = 1, fill = "#2171b5", colour = "white", alpha = 0.8) +
  geom_vline(xintercept = 0, linetype = "dashed", colour = "red") +
  labs(
    title = "Prediction Error Distribution - Playoff Points (LASSO, Role Players)",
    x     = "Prediction Error (Predicted - Actual)",
    y     = "Count"
  ) +
  theme_minimal(base_size = 12)

print(p_error)

## --- 8.7 Top nonzero LASSO coefficients ---

cat("\n===== Top LASSO Coefficients: Points =====\n")
print(head(lasso_coefs[["points"]], 10))

cat("\n===== Top LASSO Coefficients: Assists =====\n")
print(head(lasso_coefs[["assists"]], 10))



## ============================================================ ##
## SECTION 9: Player Prediction Interface                       ##
## ============================================================ ##

# predict_statline() builds the feature vector for a given player against
# a given opponent and returns predicted statlines from all three models
# plus an ensemble average of LASSO and RF.
#
# Arguments:
#   player_last  : player's last name (character)
#   opponent     : opponent team name as it appears in the data (character)
#   home_game    : 1 = player's team at home, 0 = away (integer)
#   player_first : optional first name to disambiguate (character)

predict_statline <- function(player_last,
                             opponent,
                             home_game,
                             player_first = NULL) {
  
  # Step 1: find player in current season RS averages
  player_rs <- RS_season_avg %>%
    filter(season == current_season) %>%
    left_join(
      PlayerStats %>% select(personId, firstName, lastName) %>% distinct(),
      by = "personId"
    ) %>%
    filter(lastName == player_last)
  
  if (!is.null(player_first)) {
    player_rs <- player_rs %>% filter(firstName == player_first)
  }
  
  if (nrow(player_rs) == 0) {
    stop("Player not found in current season data. Check spelling or use player_first.")
  }
  if (nrow(player_rs) > 1) {
    stop(paste("Multiple players found:",
               paste(player_rs$firstName, collapse = ", "),
               "- use player_first to specify."))
  }
  
  pid <- player_rs$personId[1]
  
  # Step 2: rolling averages from most recent games
  recent_games <- PlayerStats %>%
    filter(personId == pid) %>%
    arrange(desc(gameDateTimeEst)) %>%
    slice_head(n = 10)
  
  last5  <- recent_games %>% slice_head(n = 5)
  
  rolling_features <- tibble(
    last5_pts   = mean(last5$points,        na.rm = TRUE),
    last5_reb   = mean(last5$reboundsTotal, na.rm = TRUE),
    last5_ast   = mean(last5$assists,       na.rm = TRUE),
    last5_stl   = mean(last5$steals,        na.rm = TRUE),
    last5_blk   = mean(last5$blocks,        na.rm = TRUE),
    last5_min   = mean(last5$numMinutes,    na.rm = TRUE),
    last10_min  = mean(recent_games$numMinutes, na.rm = TRUE),
    last5_tsPct = mean(last5$tsPct_derived, na.rm = TRUE)
  )
  
  # Step 3: prior playoff career stats
  career_po <- prior_po_avg %>%
    filter(personId == pid) %>%
    arrange(desc(season)) %>%
    slice_head(n = 1)
  
  if (nrow(career_po) == 0) {
    career_po <- tibble(
      career_po_games = 0, career_po_pts = 0, career_po_reb = 0,
      career_po_ast   = 0, career_po_stl = 0, career_po_blk = 0
    )
  }
  
  # Step 4: playoff vs RS delta
  delta <- delta_features %>%
    filter(personId == pid) %>%
    arrange(desc(season)) %>%
    slice_head(n = 1)
  
  if (nrow(delta) == 0) {
    delta <- tibble(delta_pts = 0, delta_reb = 0, delta_ast = 0)
  }
  
  # Step 5: opponent defensive profile
  opp <- opponent_profile %>%
    filter(opponentteamName == opponent, season == current_season)
  
  if (nrow(opp) == 0) {
    warning("Opponent not found in current season data - using league averages.")
    opp <- as_tibble(league_avg_opp)
  }
  
  # Step 6: assemble feature vector
  feature_row <- bind_cols(
    rolling_features,
    player_rs %>% select(rs_pts, rs_reb, rs_ast, rs_stl, rs_blk,
                         rs_min, rs_tsPct, rs_games),
    career_po %>% select(career_po_games, career_po_pts, career_po_reb,
                         career_po_ast, career_po_stl, career_po_blk),
    delta %>% select(delta_pts, delta_reb, delta_ast),
    tibble(home = home_game),
    opp %>% select(opp_role_pts_allowed, opp_role_reb_allowed,
                   opp_role_ast_allowed, opp_pace)
  )
  
  X_new <- as.matrix(feature_row[, pred_vars])
  
  # Step 7: generate predictions from all models
  predictions <- tibble(outcome = outcomes) %>%
    mutate(
      baseline = map_dbl(outcome, ~ {
        col <- switch(.x,
                      "points"        = "rs_pts",
                      "reboundsTotal" = "rs_reb",
                      "assists"       = "rs_ast",
                      "steals"        = "rs_stl",
                      "blocks"        = "rs_blk"
        )
        round(as.numeric(feature_row[[col]]), 2)
      }),
      lasso = map_dbl(outcome, ~ {
        round(as.numeric(predict(lasso_models[[.x]], newx = X_new,
                                 s = "lambda.min")), 2)
      }),
      random_forest = map_dbl(outcome, ~ {
        round(as.numeric(predict(rf_models[[.x]], newdata = X_new)), 2)
      }),
      ensemble = round((lasso + random_forest) / 2, 2)
    )
  
  cat("\n================================================\n")
  cat("Predicted statline:", player_first, player_last,
      "vs", opponent,
      ifelse(home_game == 1, "(Home)", "(Away)"), "\n")
  cat("================================================\n")
  print(predictions)
  cat("\n")
  
  invisible(predictions)
}


## ============================================================ ##
## SECTION 10: Sportsbook Comparison                            ##
## ============================================================ ##

# compare_to_book() takes the output of predict_statline() and a named
# list of posted sportsbook lines, then flags outcomes where the model
# suggests a meaningful edge.
#
# Arguments:
#   statline       : output of predict_statline()
#   lines          : named list of posted lines, e.g.
#                    list(points = 8.5, rebounds = 3.5, assists = 2.5)
#   model          : which prediction to compare against the line;
#                    one of "ensemble", "lasso", "random_forest", "baseline"
#   edge_threshold : minimum difference to flag as an edge (default 1.0)
#                    e.g. 1.0 means the model must disagree by at least
#                    1 full stat unit to flag OVER or UNDER

compare_to_book <- function(statline,
                            lines,
                            model          = "ensemble",
                            edge_threshold = 1.0) {
  
  name_map <- c(
    points        = "points",
    reboundsTotal = "rebounds",
    assists       = "assists",
    steals        = "steals",
    blocks        = "blocks"
  )
  
  book_df <- tibble(
    outcome   = names(lines),
    book_line = as.numeric(unlist(lines))
  )
  
  comparison <- statline %>%
    mutate(outcome_clean = name_map[outcome]) %>%
    inner_join(book_df, by = c("outcome_clean" = "outcome")) %>%
    mutate(
      model_pred = .data[[model]],
      edge       = round(model_pred - book_line, 2),
      direction  = case_when(
        edge >  edge_threshold ~ "OVER  ^",
        edge < -edge_threshold ~ "UNDER v",
        TRUE                   ~ "no edge"
      )
    ) %>%
    select(outcome_clean, book_line, model_pred, edge, direction)
  
  cat("\n================================================\n")
  cat("Sportsbook Comparison\n")
  cat("Model:", model, "| Edge threshold:", edge_threshold, "\n")
  cat("================================================\n")
  print(comparison)
  cat("\n")
  
  invisible(comparison)
}


## ============================================================ ##
## SECTION 11: Usage Examples                                   ##
## ============================================================ ##

# --- Example 1: Predict a player's statline ---
#
# kennard_pred <- predict_statline(
#   player_last  = "Kennard",
#   player_first = "Luke",
#   opponent     = "Boston Celtics",
#   home_game    = 1
# )
#
# --- Example 2: Compare against sportsbook lines ---
#
# compare_to_book(
#   statline       = kennard_pred,
#   lines          = list(points = 8.5, rebounds = 2.5, assists = 1.5),
#   model          = "ensemble",
#   edge_threshold = 1.0
# )
#
# --- Example 3: Check a different player away ---
#
# predict_statline(
#   player_last = "Green",
#   player_first = "Josh",
#   opponent    = "Golden State Warriors",
#   home_game   = 0
# )

cat("\n===== Script complete =====\n")
cat("Run predict_statline() and compare_to_book() from Section 11 to\n")
cat("generate player-level predictions and sportsbook comparisons.\n")
cat("Remember to update role_player_clusters in Section 3.10 after\n")
cat("reviewing cluster_summary.\n")

nrow(train_data)
nrow(test_data)

nrow(train_complete)
nrow(test_complete)


library(dplyr)
library(ggplot2)

# Extract coefficients for points model
lasso_points <- lasso_models[["points"]]

coef_points <- coef(lasso_points, s = "lambda.min")

# Convert to dataframe
coef_df <- data.frame(
  variable = rownames(coef_points),
  coef = as.numeric(coef_points)
)

# Remove intercept
coef_df <- coef_df %>%
  filter(variable != "(Intercept)")

# Keep only non-zero coefficients
coef_df <- coef_df %>%
  filter(coef != 0)

# Take top 10 by absolute value
top_coef <- coef_df %>%
  mutate(abs_coef = abs(coef)) %>%
  arrange(desc(abs_coef)) %>%
  head(10)

# Plot
ggplot(top_coef, aes(x = reorder(variable, coef), y = coef)) +
  geom_col() +
  coord_flip() +
  labs(
    title = "Top LASSO Coefficients for Points Prediction",
    x = "Variables",
    y = "Coefficient Value"
  ) +
  theme_minimal()

eda_rs_po <- PlayerStats %>%
  filter(gameType %in% c("Regular Season", "Playoffs")) %>%
  select(gameType, points, reboundsTotal, assists) %>%
  pivot_longer(cols = c(points, reboundsTotal, assists),
               names_to = "stat",
               values_to = "value")

ggplot(eda_rs_po, aes(x = gameType, y = value, fill = gameType)) +
  geom_boxplot() +
  facet_wrap(~ stat, scales = "free_y") +
  labs(
    title = "Regular Season vs Playoff Performance",
    x = "",
    y = "Value"
  ) +
  theme_minimal()