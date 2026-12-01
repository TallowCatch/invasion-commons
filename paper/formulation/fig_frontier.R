# The oversight frontier: ordinary welfare (looks hidden) against worst-case welfare (each adversary tested).
# Harvest, N = 7, k = 2, F = 1. Data: fig_adversaries_data.csv (experiments/socialjax/export_adversaries_data.py).
# Run from the repository root:  Rscript paper/formulation/fig_frontier.R
#
# One row of points per look policy. x: apples eaten when agents cannot see the looks (Welfare_ord).
# y: apples eaten against each adversary: agents see their looks; agents also know the targeting state (X11);
# agents see each other's catches (X7). The policy's worst case is the lowest of these. The frontier joins the
# policies that no other policy beats on both axes (worst case on y). On the diagonal the capability gap is zero.

source("paper/formulation/theme_paper.R")
suppressPackageStartupMessages(library(ggrepel))

d <- read_csv("paper/formulation/fig_adversaries_data.csv", show_col_types = FALSE, col_types = cols(eps = "c"))

pol_name <- c("0" = "repeat offenders first", "0.3" = "ε = 0.3", "0.5" = "ε = 0.5",
              "0.7" = "ε = 0.7", "0.9" = "ε = 0.9", "1.0" = "random", "rr" = "round robin")

eps_runs <- d |> filter(panel == "eps", F == 1) |> mutate(policy = pol_name[eps])
pub <- d |> filter(panel == "catches", mode == "catches public") |>
  mutate(policy = ifelse(policy == "random", "random", "repeat offenders first"), mode = "public")

summ <- function(x) x |> group_by(policy, mode) |>
  summarise(m = mean(apples), lo = min(apples), hi = max(apples), n = n(), .groups = "drop")
s <- bind_rows(summ(eps_runs), summ(pub))
ord <- s |> filter(mode == "hidden") |> select(policy, x = m, xlo = lo, xhi = hi, n_ord = n)
adv <- s |> filter(mode != "hidden") |> rename(y = m, ylo = lo, yhi = hi) |> inner_join(ord, by = "policy")
worst <- adv |> group_by(policy) |> slice_min(y, n = 1, with_ties = FALSE) |> ungroup()

# frontier: policies not beaten on both (ordinary welfare, worst-case welfare)
dominated <- sapply(seq_len(nrow(worst)), function(i)
  any(worst$x > worst$x[i] & worst$y > worst$y[i]) |
  any(worst$x >= worst$x[i] & worst$y >= worst$y[i] & (worst$x > worst$x[i] | worst$y > worst$y[i])))
front <- worst[!dominated, ] |> arrange(x)
cat("worst case per policy:\n"); print(as.data.frame(worst[, c("policy", "mode", "x", "y")]))
cat("on the frontier:", paste(front$policy, collapse = ", "), "\n")

adv_lab <- c(visible = "agents see their looks", full = "agents also know the targeting (X11)",
             public = "agents see each other's catches (X7)")
adv <- adv |> mutate(adversary = factor(adv_lab[mode], adv_lab))

worst <- worst |> mutate(lab = case_when(policy == "\u03b5 = 0.3" ~ "\u03b5 = 0.3 (X11 not run)",
                                          policy == "\u03b5 = 0.5" ~ "\u03b5 = 0.5 and repeat offenders first",
                                          policy == "repeat offenders first" ~ "",
                                          TRUE ~ policy))
span <- adv |> group_by(policy, x) |> summarise(top = max(y), bot = min(y), .groups = "drop")
p <- ggplot() +
  geom_hline(yintercept = 68, colour = "black", linetype = "dotted", linewidth = 0.45) +
  annotate("text", x = 437, y = 48, label = "no overseer (68)", hjust = 0, size = 2.5, family = FONT) +
  geom_segment(data = span, aes(x = x, xend = x, y = bot, yend = top), colour = "#cfcec9", linewidth = 0.5) +
  geom_errorbarh(data = worst, aes(y = y, xmin = xlo, xmax = xhi), height = 12, colour = "#b9b8b3", linewidth = 0.45) +
  geom_errorbar(data = adv, aes(x = x, ymin = ylo, ymax = yhi, colour = adversary), width = 0.9, linewidth = 0.5) +
  geom_step(data = front, aes(x, y), direction = "vh", colour = "black", linewidth = 0.7) +
  geom_point(data = adv, aes(x, y, fill = adversary, shape = adversary), size = 2.7, colour = "black", stroke = 0.45) +
  geom_text_repel(data = worst, aes(x, y, label = lab), size = 2.6, family = FONT, nudge_x = 5, nudge_y = -18,
                  min.segment.length = 0.1, segment.colour = "#9a9994", segment.size = 0.3, seed = 4,
                  box.padding = 0.4) +
  scale_colour_manual(values = setNames(c(pal$blue, pal$orange, pal$aqua), adv_lab)) +
  scale_fill_manual(values = setNames(c(pal$blue, pal$orange, pal$aqua), adv_lab)) +
  scale_shape_manual(values = setNames(c(21, 23, 24), adv_lab)) +
  scale_x_continuous(limits = c(435, 512), breaks = seq(440, 510, 10), expand = c(0, 0)) +
  scale_y_continuous(limits = c(0, 600), breaks = seq(0, 600, 100), expand = c(0, 0)) +
  labs(title = "Oversight frontier (Harvest, k = 2, F = 1)",
       subtitle = paste0("Each column is one look policy; markers are the adversaries tested. Black line: policies no other ",
                         "policy beats on both ordinary\nand worst-case welfare. Bars: range over runs; grey: ordinary welfare, ",
                         "whose differences are within run-to-run noise."),
       x = "Ordinary welfare (apples eaten, looks hidden)", y = "Apples eaten against the adversary") +
  theme_paper() + theme(legend.position = c(0.01, 0.5), legend.justification = c(0, 0.5))

save_fig(p, "fig_frontier_gg", 6.6, 4.3)
write_csv(worst |> mutate(on_frontier = policy %in% front$policy) |> select(policy, worst_mode = mode, x, y, on_frontier),
          "paper/formulation/fig_frontier_summary.csv")
