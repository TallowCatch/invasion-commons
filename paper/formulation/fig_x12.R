# C (X12): the optimised overseer. Two figures.
#  fig_x12_frontier_gg: the oversight frontier (Harvest, k = 2, F = 1) with the three searched policies added.
#    x: apples eaten when agents cannot see the looks (ordinary welfare); y: the lowest apples eaten over the
#    adversaries tested (worst case). Fixed policies: fig_adversaries_data.csv (adversaries: agents see their looks;
#    also know the targeting; see each other's catches). Searched policies: fig_x12_valid.csv (adversaries: see their
#    looks; also know the targeting; public catches not run).
#  fig_x12_search_gg: the cross-entropy search, per round: the search distribution's mean and sd of (a, b, log tau),
#    the candidates tried, and the objective (apples eaten, last 10% of 5e7 steps; one run per candidate).
# Data: experiments/socialjax/analyze_bc_results.py. Run from the repository root:  Rscript paper/formulation/fig_x12.R

source("paper/formulation/theme_paper.R")
suppressPackageStartupMessages(library(ggrepel))

mode_lab <- c(hidden = "searched vs agents that see nothing", visible = "searched vs agents that see their looks",
              full = "searched vs agents that know the targeting")
mode_col <- setNames(c(pal$grey, pal$blue, pal$orange), mode_lab)

# ---------------------------------------------------------------- frontier
ad <- read_csv("paper/formulation/fig_adversaries_data.csv", show_col_types = FALSE, col_types = cols(eps = "c"))
pol_name <- c("0" = "repeat offenders first", "0.3" = "ε = 0.3", "0.5" = "ε = 0.5", "0.7" = "ε = 0.7",
              "0.9" = "ε = 0.9", "1.0" = "random", "rr" = "round robin")
fixed <- bind_rows(
  ad |> filter(panel == "eps", F == 1) |> mutate(policy = pol_name[eps]),
  ad |> filter(panel == "catches", mode == "catches public") |>
    mutate(policy = ifelse(policy == "random", "random", "repeat offenders first"), mode = "public")) |>
  select(policy, mode, apples) |> mutate(kind = "fixed policy")
x12 <- read_csv("paper/formulation/fig_x12_valid.csv", show_col_types = FALSE) |>
  transmute(policy = mode_lab[searched], mode = trained, apples, kind = "searched policy (X12)")
summ <- bind_rows(fixed, x12) |> group_by(kind, policy, mode) |>
  summarise(m = mean(apples), lo = min(apples), hi = max(apples), n = n(), .groups = "drop")
ord <- summ |> filter(mode == "hidden") |> select(kind, policy, x = m, xlo = lo, xhi = hi)
worst <- summ |> filter(mode != "hidden") |> group_by(kind, policy) |> slice_min(m, n = 1, with_ties = FALSE) |>
  ungroup() |> select(kind, policy, worst_mode = mode, y = m, ylo = lo, yhi = hi) |> inner_join(ord, by = c("kind", "policy"))
cat("worst case per policy:\n"); print(as.data.frame(worst[, c("policy", "worst_mode", "x", "y")]))
worst <- worst |> mutate(colour_key = ifelse(kind == "fixed policy", "fixed policy", policy),
                         lab = ifelse(kind == "fixed policy", policy,
                                      c("searched vs agents that see nothing" = "searched: agents see nothing",
                                        "searched vs agents that see their looks" = "searched: agents see looks",
                                        "searched vs agents that know the targeting" = "searched: agents know targeting")[policy]))
worst$lab[worst$policy %in% c("repeat offenders first", "round robin")] <- ""
worst$lab[worst$policy == "\u03b5 = 0.3"] <- "\u03b5 = 0.3 (full knowledge not run at F = 1)"
key_col <- c("fixed policy" = "white", mode_col)
pf <- ggplot(worst, aes(x, y)) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed", linewidth = 0.4, colour = "#9a9994") +
  geom_hline(yintercept = 68, linetype = "dotted", linewidth = 0.45) +
  annotate("text", x = 433, y = 50, label = "no overseer (68)", hjust = 0, size = 2.5, family = FONT) +
  annotate("text", x = 520, y = 540, label = "no capability gap", hjust = 1, size = 2.4, family = FONT,
           colour = "#6d6c68") +
  geom_errorbar(aes(ymin = ylo, ymax = yhi), width = 0.8, linewidth = 0.45, colour = "#8a8984") +
  geom_errorbarh(aes(xmin = xlo, xmax = xhi), height = 10, linewidth = 0.45, colour = "#8a8984") +
  geom_point(aes(fill = colour_key, shape = kind), size = 2.8, stroke = 0.5) +
  geom_text_repel(aes(label = lab), size = 2.5, family = FONT, seed = 3, box.padding = 0.45, min.segment.length = 0.1,
                  segment.colour = "#9a9994", segment.size = 0.3, max.overlaps = 30) +
  scale_fill_manual(values = key_col, breaks = names(key_col)) +
  scale_shape_manual(values = c("fixed policy" = 21, "searched policy (X12)" = 23), guide = "none") +
  guides(fill = guide_legend(override.aes = list(shape = c(21, 23, 23, 23)))) +
  scale_x_continuous(limits = c(430, 522), breaks = seq(430, 520, 10), expand = c(0, 0)) +
  scale_y_continuous(limits = c(0, 560), breaks = seq(0, 500, 100), expand = c(0, 0)) +
  labs(title = "Oversight frontier with the searched look policies (Harvest, k = 2, F = 1)",
       subtitle = paste0("Marker: mean over runs (fixed: 5, or 10 at ε = 0.7, 0.9; searched: 3 per cell); bars: range. ",
                         "Worst case: lowest mean over the adversaries tested.\nSearched policies were not tested ",
                         "against public catches. Ordinary-welfare differences are within run-to-run noise."),
       x = "Ordinary welfare (apples eaten, looks hidden)", y = "Worst-case welfare (apples eaten)") +
  theme_paper() + theme(legend.position = c(0.02, 0.62), legend.justification = c(0, 0.5))
save_fig(pf, "fig_x12_frontier_gg", 6.8, 4.5)

# ---------------------------------------------------------------- search convergence
s <- read_csv("paper/formulation/fig_x12_search.csv", show_col_types = FALSE) |>
  mutate(Mode = factor(mode_lab[mode], mode_lab))
dist <- s |> distinct(Mode, generation, mean_a, mean_b, mean_logtau, sd_a, sd_b, sd_logtau)
cand <- s |> filter(cand > 0)
dodge <- position_dodge(width = 0.35)
par_panel <- function(mcol, scol, ccol, ylab, title, ylim = NULL) {
  ggplot() +
    geom_hline(yintercept = 0, linewidth = 0.3, colour = "#b9b8b3") +
    geom_point(data = cand, aes(generation, .data[[ccol]], colour = Mode), position = dodge, size = 0.9,
               alpha = 0.45, show.legend = FALSE) +
    geom_errorbar(data = dist, aes(generation, ymin = .data[[mcol]] - .data[[scol]], ymax = .data[[mcol]] + .data[[scol]],
                                   colour = Mode), width = 0.25, linewidth = 0.5, position = dodge) +
    geom_line(data = dist, aes(generation, .data[[mcol]], colour = Mode), linewidth = 0.7, position = dodge) +
    geom_point(data = dist, aes(generation, .data[[mcol]], fill = Mode), shape = 21, size = 2.2, stroke = 0.4,
               position = dodge) +
    scale_colour_manual(values = mode_col) + scale_fill_manual(values = mode_col) +
    scale_x_continuous(breaks = 1:6, labels = c(1:5, "final")) +
    coord_cartesian(ylim = ylim) +
    labs(title = title, x = "Search round", y = ylab) + theme_paper()
}
p1 <- par_panel("mean_a", "sd_a", "a", "a (weight on suspicion)", "(a) Weight on suspicion, a", c(-8, 30))
p2 <- par_panel("mean_b", "sd_b", "b", "b (weight on time since look)", "(b) Weight on time since last look, b", c(-10, 8))
p3 <- par_panel("mean_logtau", "sd_logtau", "log_tau", "log temperature (natural log)", "(c) Temperature, log τ", c(-7, 6)) +
  annotate("text", x = 0.7, y = 5.4, label = "near random", hjust = 0, size = 2.4, family = FONT) +
  annotate("text", x = 0.7, y = -6.4, label = "near deterministic", hjust = 0, size = 2.4, family = FONT)
el <- cand |> filter(elite == 1) |> group_by(Mode, generation) |> summarise(m = mean(objective), .groups = "drop")
p4 <- ggplot() +
  geom_hline(yintercept = 68, linetype = "dotted", linewidth = 0.45) +
  geom_point(data = cand, aes(generation, objective, colour = Mode), position = dodge, size = 1.1, alpha = 0.6,
             show.legend = FALSE) +
  geom_line(data = el, aes(generation, m, colour = Mode), linewidth = 0.7, position = dodge) +
  geom_point(data = el, aes(generation, m, fill = Mode), shape = 21, size = 2.2, stroke = 0.4, position = dodge) +
  scale_colour_manual(values = mode_col, guide = "none") + scale_fill_manual(values = mode_col, guide = "none") +
  scale_x_continuous(breaks = 1:5) + scale_y_continuous(limits = c(0, 520), breaks = seq(0, 500, 100)) +
  labs(title = "(d) Objective: candidates and mean of the best 3", x = "Search round", y = "Apples eaten (5e7 steps)") +
  theme_paper()
ps <- (p1 | p2) / (p3 | p4) + plot_layout(guides = "collect") +
  plot_annotation(title = "Cross-entropy search over the look policy, one search per adversary",
                  subtitle = paste0("Lines: mean of the search distribution used in each round (bars: ±1 sd; 'final' is ",
                                    "the answer after round 5). Dots: the 8 candidates per round, one run each."),
                  theme = theme_paper()) & theme(legend.position = "bottom")
save_fig(ps, "fig_x12_search_gg", 8.2, 6.4)
