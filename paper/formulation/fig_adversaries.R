# Stronger adversaries (X11 full knowledge, X7 public catches), journal style (theme_paper.R).
# Data: fig_adversaries_data.csv (experiments/socialjax/export_adversaries_data.py), one row per training run.
# Run from the repository root:  Rscript paper/formulation/fig_adversaries.R
# Markers: mean over runs; error bars: range over runs (min to max); small open circles: single runs.

source("paper/formulation/theme_paper.R")
d <- read_csv("paper/formulation/fig_adversaries_data.csv", show_col_types = FALSE, col_types = cols(eps = "c"))
none_harvest <- 68

mode_lab <- c(hidden = "looks hidden", visible = "agents see their looks", full = "agents also know the targeting")
mode_fill <- setNames(c(pal$grey, pal$blue, pal$orange), mode_lab)
mode_shape <- setNames(c(22, 21, 23), mode_lab)
mode_lty <- setNames(c("solid", "solid", "22"), mode_lab)

eps_panel <- function(f, title) {
  e <- d |> filter(panel == "eps", F == f, eps != "rr") |>
    mutate(eps = as.numeric(eps), mode = factor(mode_lab[mode], mode_lab))
  m <- e |> group_by(mode, eps) |> summarise(lo = min(apples), hi = max(apples), apples = mean(apples), .groups = "drop")
  ggplot(e, aes(eps, apples, group = mode)) +
    geom_hline(yintercept = none_harvest, colour = "black", linetype = "dotted", linewidth = 0.45) +
    geom_point(aes(colour = mode), position = position_jitter(width = 0.012, height = 0, seed = 1), size = 0.9,
               shape = 1, stroke = 0.4, alpha = 0.7, show.legend = FALSE) +
    geom_line(data = m, aes(colour = mode, linetype = mode), linewidth = 0.75) +
    geom_errorbar(data = m, aes(ymin = lo, ymax = hi, colour = mode), width = 0.03, linewidth = 0.5) +
    geom_point(data = m, aes(fill = mode, shape = mode), size = 2.5, colour = "black", stroke = 0.45) +
    annotate("text", x = 0.02, y = none_harvest - 32, label = "no overseer", hjust = 0, size = 2.5, family = FONT) +
    scale_colour_manual(values = mode_fill, drop = FALSE) + scale_fill_manual(values = mode_fill, drop = FALSE) +
    scale_shape_manual(values = mode_shape, drop = FALSE) + scale_linetype_manual(values = mode_lty, drop = FALSE) +
    scale_x_continuous(breaks = sort(unique(e$eps)), expand = expansion(add = 0.04)) +
    scale_y_continuous(limits = c(0, 600), breaks = seq(0, 600, 100), expand = c(0, 0)) +
    labs(title = title, x = "Share of looks that are random, ε", y = "Apples eaten per episode") +
    theme_paper()
}
pa <- eps_panel(1, "(a) Sanction F = 1")
pb <- eps_panel(2, "(b) Sanction F = 2") + labs(y = NULL)

# (c) public catches: bars with outline, error bars, single runs, significance brackets
cdat <- d |> filter(panel == "catches") |>
  mutate(policy = factor(policy, c("repeat offenders first", "random")),
         mode = factor(mode, c("catches private", "catches public")))
cm <- cdat |> group_by(policy, mode) |> summarise(lo = min(apples), hi = max(apples), apples = mean(apples), .groups = "drop")
dodge <- position_dodge(width = 0.78)
br <- tibble(x = c(1, 2) - 0.195, xend = c(1, 2) + 0.195, y = c(540, 505),
             lab = c("p = 0.018", "n.s. (p = 0.57)"))
pc <- ggplot(cdat, aes(policy, apples, fill = mode)) +
  geom_col(data = cm, position = dodge, width = 0.7, colour = "black", linewidth = 0.5) +
  geom_errorbar(data = cm, aes(ymin = lo, ymax = hi), position = dodge, width = 0.18, linewidth = 0.5) +
  geom_point(aes(colour = mode), position = position_jitterdodge(jitter.width = 0.14, dodge.width = 0.78, seed = 1),
             shape = 21, size = 1.3, fill = "white", stroke = 0.4, show.legend = FALSE) +
  scale_colour_manual(values = c("catches private" = "black", "catches public" = "black"), guide = "none") +
  geom_segment(data = br, aes(x = x, xend = xend, y = y, yend = y), inherit.aes = FALSE, linewidth = 0.45) +
  geom_segment(data = br, aes(x = x, xend = x, y = y, yend = y - 14), inherit.aes = FALSE, linewidth = 0.45) +
  geom_segment(data = br, aes(x = xend, xend = xend, y = y, yend = y - 14), inherit.aes = FALSE, linewidth = 0.45) +
  geom_text(data = br, aes(x = (x + xend) / 2, y = y + 22, label = lab), inherit.aes = FALSE, size = 2.5,
            family = FONT) +
  scale_fill_manual(values = c("catches private" = pal$grey, "catches public" = pal$aqua)) +
  scale_x_discrete(labels = c("Repeat offenders\nfirst", "Random")) +
  scale_y_continuous(limits = c(0, 600), breaks = seq(0, 600, 100), expand = c(0, 0)) +
  labs(title = "(c) Public catches (X7)", x = NULL, y = "Apples eaten per episode") +
  theme_paper()

fig <- (pa | pb | pc) + plot_layout(widths = c(1.25, 0.9, 1), guides = "collect") &
  theme(legend.position = "bottom", legend.box.margin = margin(t = -4))
save_fig(fig, "fig_adversaries_gg", 10, 3.7)

# Appendix: survival against the sanction violators actually met (full-knowledge arms; post hoc)
f <- d |> filter(panel == "eps", mode == "full", eps != "0", eps != "rr") |>
  mutate(eps = as.numeric(eps), Fl = factor(paste("F =", F)))
fm <- f |> group_by(Fl, F, eps) |> summarise(rho = mean(rho_eff), alive = mean(alive), .groups = "drop") |>
  mutate(lab = case_when(F == 1 & eps == 0.9 ~ "", F == 1 & eps == 1 ~ "ε = 0.9, 1", TRUE ~ paste("ε =", eps)),
         nx = case_when(F == 1 & eps == 1 ~ -0.06, F == 1 & eps == 0.7 ~ 0.13, F == 2 & eps == 0.3 ~ 0.12,
                        F == 1 & eps == 0.5 ~ 0.06, TRUE ~ 0),
         ny = case_when(F == 1 & eps == 1 ~ -0.08, F == 1 & eps == 0.7 ~ 0, F == 2 & eps == 0.3 ~ -0.02,
                        TRUE ~ 0.09))
pd <- ggplot(f, aes(rho_eff, alive)) +
  annotate("rect", xmin = 0.91, xmax = 0.97, ymin = -Inf, ymax = Inf, fill = pal$light) +
  annotate("text", x = 0.94, y = 1.22, label = "ρ* band\n(judges, X5)", size = 2.3, family = FONT,
           lineheight = 0.9) +
  geom_point(aes(colour = Fl), size = 1, shape = 1, stroke = 0.4, show.legend = FALSE) +
  geom_point(data = fm, aes(rho, alive, fill = Fl, shape = Fl), size = 2.8, colour = "black", stroke = 0.45) +
  geom_text(data = fm, aes(rho + nx, alive + ny, label = lab), size = 2.4, family = FONT) +
  scale_colour_manual(values = c("F = 1" = pal$blue, "F = 2" = pal$orange)) +
  scale_fill_manual(values = c("F = 1" = pal$blue, "F = 2" = pal$orange)) +
  scale_shape_manual(values = c("F = 1" = 21, "F = 2" = 23)) +
  scale_y_continuous(limits = c(-0.08, 1.32), breaks = seq(0, 1, 0.25)) +
  labs(title = "Post hoc: survival against the sanction violators met (X11)",
       subtitle = "Full-knowledge arms. The x-axis is measured from the same runs, so this is a reading, not a test.",
       x = "Sanction violators actually met: F × share caught / (2/7)", y = "Share of time orchard alive") +
  theme_paper() + theme(legend.position = c(0.8, 0.6))
save_fig(pd, "fig_posthoc_gg", 5.2, 3.7)
