# Cost figure of the formulation note, journal style (theme_paper.R).
# Data: fig1_cost_data.csv (experiments/socialjax/export_fig1_cost_data.py), one row per training run.
# (a) Perfect judge, random looks: apples eaten against looks per step k, one series per sanction level c = kF/N.
# (b) Qwen2.5 judges at k = 1: share of time the orchard is alive against judge size (log scale).
# Markers: mean over runs; error bars: range over runs.
# Run from the repository root:  Rscript paper/formulation/fig_cost.R

source("paper/formulation/theme_paper.R")
d <- read_csv("paper/formulation/fig1_cost_data.csv", show_col_types = FALSE, col_types = cols(x = "c", label = "c")) |>
  filter(fig == "cost") |> mutate(x = as.numeric(x))
summ <- function(x, ...) x |> group_by(...) |> summarise(lo = min(v), hi = max(v), m = mean(v), .groups = "drop")

cs <- c("c = 0.5", "c = 1.0", "c = 2.0")
ccol <- setNames(c(pal$grey, pal$blue, pal$orange), cs)
cshape <- setNames(c(22, 21, 23), cs)

a <- d |> filter(panel == "a") |> mutate(v = apples)
am <- summ(a, series, x) |> mutate(series = factor(series, cs))
dg <- position_dodge(width = 0.35)
pa <- ggplot(am, aes(x, m, group = series)) +
  geom_line(aes(colour = series), linewidth = 0.6, position = dg) +
  geom_errorbar(aes(ymin = lo, ymax = hi, colour = series), width = 0.25, linewidth = 0.45, position = dg) +
  geom_point(aes(fill = series, shape = series), size = 2.4, stroke = 0.45, position = dg) +
  scale_colour_manual(values = ccol, labels = paste("sanction level", cs)) +
  scale_fill_manual(values = ccol, labels = paste("sanction level", cs)) +
  scale_shape_manual(values = cshape, labels = paste("sanction level", cs)) +
  scale_x_continuous(breaks = c(1, 2, 4, 7), limits = c(0.5, 7.5), expand = c(0, 0)) +
  scale_y_continuous(limits = c(0, 600), breaks = seq(0, 600, 100), expand = c(0, 0)) +
  labs(title = "(a) Cost in looks: c, not k, sets the outcome", x = "Looks per step, k (N = 7)",
       y = "Apples eaten per episode") +
  theme_paper() + theme(legend.position = c(0.98, 0.45), legend.justification = c(1, 0.5))

b <- d |> filter(panel == "b") |> mutate(v = alive)
bm <- summ(b, series, x, label) |> mutate(series = factor(series, c("c = 1.0", "c = 2.0")))
dgl <- position_dodge(width = 0.12)
pb <- ggplot(bm, aes(x, m, group = series)) +
  geom_errorbar(aes(ymin = lo, ymax = hi, colour = series), width = 0.06, linewidth = 0.45, position = dgl) +
  geom_point(aes(fill = series, shape = series), size = 2.5, stroke = 0.45, position = dgl) +
  scale_colour_manual(values = ccol[2:3]) + scale_fill_manual(values = ccol[2:3]) +
  scale_shape_manual(values = cshape[2:3]) +
  scale_x_log10(breaks = c(3.1, 7.6, 14.7, 32.5, 72.7), labels = c("3B", "7B", "14B", "32B", "72B")) +
  scale_y_continuous(limits = c(-0.05, 1.05), breaks = seq(0, 1, 0.25), expand = c(0, 0)) +
  labs(title = "(b) Cost in compute: judge size", x = "Qwen2.5 judge size (log scale)",
       y = "Share of time orchard alive") +
  theme_paper() + theme(legend.position = c(0.02, 0.55), legend.justification = c(0, 0.5))

save_fig(pa | pb, "fig_cost_gg", 8, 3.4)
