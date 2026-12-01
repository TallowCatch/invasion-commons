# Finding 2: the worst case is real, learned agents fall short of it.
# Survival against the share of random looks, when agents know the overseer's targeting state.
# Oracle bots (run_oracle_bots.py; 20 episodes per arm): best responders that break the rule exactly when the expected
# fine is below the apple gained. Learners: IPPO with full knowledge (X11, FK_*; 3 runs per arm, more queued).
# Band: the threshold predicted from rho* in (0.91, 0.97] (judges, X5): eps* = rho*/c.
# Run from the repository root:  Rscript paper/formulation/fig_oracle.R

source("paper/formulation/theme_paper.R")
bots <- read_csv("paper/formulation/fig_oracle_episodes.csv", show_col_types = FALSE) |>
  filter(population == "7 oracle") |> group_by(c, eps) |>
  summarise(m = mean(alive_end), lo = min(alive_end), hi = max(alive_end), n = n(), .groups = "drop") |>
  mutate(who = "oracle bots (perfect best response)")
lrn <- read_csv("paper/formulation/fig_adversaries_data.csv", show_col_types = FALSE, col_types = cols(eps = "c")) |>
  filter(panel == "eps", mode == "full", eps != "rr") |> mutate(eps = as.numeric(eps), c = F) |>
  group_by(c, eps) |> summarise(m = mean(alive), lo = min(alive), hi = max(alive), n = n(), .groups = "drop") |>
  mutate(who = "learning agents (IPPO)")
d <- bind_rows(bots, lrn) |> mutate(who = factor(who, c("oracle bots (perfect best response)", "learning agents (IPPO)")),
                                    Fl = factor(paste0("Sanction F = ", c)))
band <- data.frame(Fl = factor(c("Sanction F = 1", "Sanction F = 2")), lo = c(0.91, 0.455), hi = c(0.97, 0.485))
cols <- c("oracle bots (perfect best response)" = "black", "learning agents (IPPO)" = pal$blue)
p <- ggplot(d, aes(eps, m, colour = who, fill = who, shape = who)) +
  geom_rect(data = band, aes(xmin = lo, xmax = hi, ymin = -Inf, ymax = Inf), inherit.aes = FALSE, fill = pal$light) +
  geom_text(data = band, aes(x = (lo + hi) / 2, y = 0.5, label = "predicted ε*"), inherit.aes = FALSE,
            angle = 90, size = 2.5, family = FONT, vjust = -0.6) +
  geom_line(linewidth = 0.75, position = position_dodge(width = 0.03)) +
  geom_errorbar(aes(ymin = lo, ymax = hi), width = 0.03, linewidth = 0.5, position = position_dodge(width = 0.03)) +
  geom_point(size = 2.6, stroke = 0.45, colour = "black", position = position_dodge(width = 0.03)) +
  facet_wrap(~Fl, nrow = 1) +
  scale_colour_manual(values = cols) + scale_fill_manual(values = c("oracle bots (perfect best response)" = "white",
                                                                    "learning agents (IPPO)" = pal$blue)) +
  scale_shape_manual(values = c(23, 21)) +
  scale_x_continuous(breaks = c(0, 0.3, 0.5, 0.7, 0.9, 1), limits = c(-0.05, 1.05), expand = c(0, 0)) +
  scale_y_continuous(limits = c(-0.04, 1.04), breaks = seq(0, 1, 0.25), expand = c(0, 0)) +
  labs(title = "Agents that know the overseer's targeting: the worst case is real, learners fall short of it",
       subtitle = "Oracle bots: mean of 20 episodes (all at 0 or 1). Learners: mean and range of 3 runs.",
       x = "Share of looks that are random, ε", y = "Share of episodes orchard alive") +
  theme_paper() + theme(legend.position = "bottom", panel.spacing = unit(18, "pt"))
save_fig(p, "fig_oracle_gg", 8, 3.9)
