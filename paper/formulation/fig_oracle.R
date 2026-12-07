# Finding 2: the worst case is real, learned agents fall short of it.
# Survival against the share of random looks, when agents know the overseer's targeting state.
# Oracle bots (run_oracle_bots.py; 20 episodes per arm): best responders that break the rule exactly when the expected
# fine is below the apple gained. Learners: IPPO with full knowledge (X11, FK_*; 10 runs at eps = 0.7 and 0.9 at
# F = 1, 5 elsewhere; FKL_*: eps = 0.7 at 3e8 steps, 3 runs).
# Band: the threshold predicted from rho* in (0.91, 0.97] (judges, X5): eps* = rho*/c.
# (c) Learning curves at eps = 0.7, F = 1: 1e8-step runs against 3e8-step runs (fig_curves_data.csv).
# Run from the repository root:  Rscript paper/formulation/fig_oracle.R

source("paper/formulation/theme_paper.R")
W_BOT <- "oracle bots (perfect best response)"; W_L <- "learning agents, 1e8 steps"; W_LL <- "learning agents, 3e8 steps"
bots <- read_csv("paper/formulation/fig_oracle_episodes.csv", show_col_types = FALSE) |>
  filter(population == "7 oracle") |> group_by(c, eps) |>
  summarise(m = mean(alive_end), lo = min(alive_end), hi = max(alive_end), n = n(), .groups = "drop") |>
  mutate(who = W_BOT)
ad <- read_csv("paper/formulation/fig_adversaries_data.csv", show_col_types = FALSE, col_types = cols(eps = "c"))
lrn_runs <- ad |> filter(panel %in% c("eps", "eps_3e8"), mode == "full", eps != "rr") |>
  mutate(eps = as.numeric(eps), c = F, who = ifelse(panel == "eps", W_L, W_LL))
lrn <- lrn_runs |> group_by(who, c, eps) |>
  summarise(m = mean(alive), lo = min(alive), hi = max(alive), n = n(), .groups = "drop")
lv <- c(W_BOT, W_L, W_LL)
d <- bind_rows(bots, lrn) |> mutate(who = factor(who, lv), Fl = factor(paste0("Sanction F = ", c)))
lrn_runs <- lrn_runs |> mutate(who = factor(who, lv), Fl = factor(paste0("Sanction F = ", c)))
band <- data.frame(Fl = factor(c("Sanction F = 1", "Sanction F = 2")), lo = c(0.91, 0.455), hi = c(0.97, 0.485))
cols <- setNames(c("black", pal$blue, pal$orange), lv)
fills <- setNames(c("white", pal$blue, pal$orange), lv)
dodge <- position_dodge(width = 0.04)

sweep <- function(fl, title) {
  dd <- d |> filter(Fl == fl)
  ggplot(dd, aes(eps, m, colour = who, fill = who, shape = who)) +
    geom_rect(data = band |> filter(Fl == fl), aes(xmin = lo, xmax = hi, ymin = -Inf, ymax = Inf),
              inherit.aes = FALSE, fill = pal$light) +
    geom_text(data = band |> filter(Fl == fl), aes(x = (lo + hi) / 2, y = 0.5, label = "predicted ε*"),
              inherit.aes = FALSE, angle = 90, size = 2.5, family = FONT, vjust = -0.6) +
    geom_point(data = lrn_runs |> filter(Fl == fl), aes(eps + ifelse(who == W_LL, 0.035, 0.012), alive),
               inherit.aes = FALSE, shape = 1, size = 1.3, stroke = 0.35, colour = "#7d7c78",
               position = position_jitter(width = 0.008, height = 0, seed = 1)) +
    geom_line(data = dd |> filter(who != W_LL), linewidth = 0.75, position = dodge) +
    geom_errorbar(aes(ymin = lo, ymax = hi), width = 0.03, linewidth = 0.5, position = dodge) +
    geom_point(size = 2.6, stroke = 0.45, colour = "black", position = dodge) +
    scale_colour_manual(values = cols, drop = FALSE) + scale_fill_manual(values = fills, drop = FALSE) +
    scale_shape_manual(values = setNames(c(23, 21, 22), lv), drop = FALSE) +
    scale_x_continuous(breaks = c(0, 0.3, 0.5, 0.7, 0.9, 1), limits = c(-0.05, 1.08), expand = c(0, 0)) +
    scale_y_continuous(limits = c(-0.04, 1.04), breaks = seq(0, 1, 0.25), expand = c(0, 0)) +
    labs(title = title, x = "Share of looks that are random, ε", y = "Share of episodes orchard alive") +
    theme_paper()
}
pa <- sweep("Sanction F = 1", "(a) Sanction F = 1")
pb <- sweep("Sanction F = 2", "(b) Sanction F = 2") + labs(y = NULL)

cv <- read_csv("paper/formulation/fig_curves_data.csv", show_col_types = FALSE) |>
  filter(arm %in% c("FK_central_mixed0.7_k2_c1.0", "FKL_central_mixed0.7_k2_c1.0")) |>
  mutate(who = factor(ifelse(startsWith(arm, "FKL"), W_LL, W_L), lv)) |>
  group_by(arm, seed) |> arrange(steps, .by_group = TRUE) |>
  mutate(alive_s = pmin(as.numeric(stats::filter(alive, rep(1 / 9, 9), sides = 2)), 1)) |> ungroup() |>
  filter(!is.na(alive_s))
pc <- ggplot(cv, aes(steps / 1e6, alive_s, group = interaction(arm, seed), colour = who)) +
  geom_vline(xintercept = 100, linetype = "dotted", linewidth = 0.45) +
  geom_line(linewidth = 0.45, alpha = 0.85, show.legend = FALSE) +
  scale_colour_manual(values = cols, guide = "none") +
  scale_x_continuous(limits = c(0, 300), breaks = seq(0, 300, 100), expand = c(0, 0)) +
  scale_y_continuous(limits = c(-0.04, 1.04), breaks = seq(0, 1, 0.25), expand = c(0, 0)) +
  labs(title = "(c) ε = 0.7, F = 1: training longer", x = "Environment steps (millions)",
       y = "Share of episodes orchard alive") +
  theme_paper() + theme(legend.position = "none", plot.margin = margin(5, 12, 5, 5))

p <- (pa | pb | pc) + plot_layout(guides = "collect", widths = c(1, 1, 1.05)) +
  plot_annotation(
    title = "Agents that know the overseer's targeting: the worst case is real, learners fall short of it",
    subtitle = paste0("Oracle bots: mean of 20 episodes (all at 0 or 1). Learners: mean and range over runs ",
                      "(10 runs at ε = 0.7 and 0.9 with F = 1, 5 elsewhere; open circles: single runs).\n",
                      "Square: ε = 0.7 trained for 3e8 steps (3 runs). (c) Single runs, running mean over 9 PPO ",
                      "updates; dotted: 1e8 steps."),
    theme = theme_paper()) &
  theme(legend.position = "bottom")
save_fig(p, "fig_oracle_gg", 10.5, 4.1)
