# Appendix: learning curves for the stronger-adversary arms (X11, X7). Harvest, N = 7, k = 2, F = 1, 1e8 steps.
# Data: fig_curves_data.csv (experiments/socialjax/export_adversaries_data.py): one row per PPO update per run.
# Line: mean over runs; band: range over runs (min to max). Each run is first smoothed with a centred running mean
# over 9 updates (2.3M steps). Journal style from theme_paper.R.
# Run from the repository root:  Rscript paper/formulation/fig_curves.R

source("paper/formulation/theme_paper.R")
d <- read_csv("paper/formulation/fig_curves_data.csv", show_col_types = FALSE)

roll <- function(x, k = 9) as.numeric(stats::filter(x, rep(1 / k, k), sides = 2))
d <- d |> group_by(arm, seed) |> arrange(steps, .by_group = TRUE) |>
  mutate(apples_s = roll(apples), alive_s = roll(alive)) |> ungroup() |> filter(!is.na(apples_s))

fk_lab <- c("full knowledge, eps = 0 (repeat offenders)" = "ε = 0", "full knowledge, eps = 0.5" = "ε = 0.5",
            "full knowledge, eps = 0.7" = "ε = 0.7", "full knowledge, eps = 0.9" = "ε = 0.9",
            "full knowledge, random" = "ε = 1 (random)")
fk_col <- setNames(eps_ramp, fk_lab)
pc_lab <- c("hidden, repeat offenders" = "repeat offenders, catches private",
            "public catches, repeat offenders" = "repeat offenders, catches public",
            "public catches, random" = "random, catches public")
pc_col <- setNames(c(pal$grey, pal$aqua, pal$blue), pc_lab)

curve_panel <- function(sub, labs_map, cols, y, ylab, title, ylim, ybreaks) {
  sub <- sub |> mutate(group = factor(labs_map[label], labs_map))
  m <- sub |> group_by(group, steps) |>
    summarise(v = mean(.data[[y]]), lo = min(.data[[y]]), hi = max(.data[[y]]), .groups = "drop")
  ggplot(m, aes(steps / 1e6, v, colour = group, fill = group)) +
    geom_ribbon(aes(ymin = lo, ymax = hi), alpha = 0.22, colour = NA) +
    geom_line(linewidth = 0.8) +
    scale_colour_manual(values = cols) + scale_fill_manual(values = cols) +
    scale_x_continuous(limits = c(0, 100), breaks = seq(0, 100, 25), expand = c(0, 0)) +
    scale_y_continuous(limits = ylim, breaks = ybreaks, expand = c(0, 0)) +
    labs(title = title, x = "Environment steps (millions)", y = ylab) +
    theme_paper() + theme(legend.position = "bottom", plot.margin = margin(5, 14, 5, 5))
}

fk <- d |> filter(label %in% names(fk_lab)) |> mutate(alive_s = pmin(alive_s, 1))
pc <- d |> filter(label %in% names(pc_lab)) |> mutate(alive_s = pmin(alive_s, 1))
pa <- curve_panel(fk, fk_lab, fk_col, "apples_s", "Apples eaten per episode",
                  "(a) Agents know the targeting: apples", c(0, 600), seq(0, 600, 100))
pb <- curve_panel(fk, fk_lab, fk_col, "alive_s", "Share of episodes orchard alive",
                  "(b) Agents know the targeting: survival", c(0, 1.0001), seq(0, 1, 0.25))
pc1 <- curve_panel(pc, pc_lab, pc_col, "apples_s", "Apples eaten per episode",
                   "(c) Public catches: apples", c(0, 600), seq(0, 600, 100))
pd <- curve_panel(pc, pc_lab, pc_col, "alive_s", "Share of episodes orchard alive",
                  "(d) Public catches: survival", c(0, 1.0001), seq(0, 1, 0.25))

row1 <- (pa | pb) + plot_layout(guides = "collect") & theme(legend.position = "bottom")
row2 <- (pc1 | pd) + plot_layout(guides = "collect") & theme(legend.position = "bottom")
fig <- wrap_elements(row1) / wrap_elements(row2)
save_fig(fig, "fig_curves_gg", 9, 6.8)
