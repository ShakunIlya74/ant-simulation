# ODD Model v1

This model studies how ant-colony success changes when communication quality and colony-over-self prioritization are varied in a simplified 2D world.

## Entities and State Variables

- Environment: one plain non-toroidal grid with a central nest zone, depleting and regenerating food patches, a pheromone trail field, and a short-range recruitment field.
- Worker ants: energy, age, task state, carrying status, role bias, and movement history.
- Colony: shared food store, brood stages (`eggs`, `larvae`, `pupae`), queen presence, and aggregate counters for adult emergence, deaths, and worker reproduction events.

## Process Overview

Each tick executes `sense -> decide -> act -> environment update -> demography -> metrics`.

- Sense: workers lose metabolic energy, perceive nearby food and signals with communication failures.
- Decide: workers compute utilities for colony tasks and self tasks using `colony_priority`.
- Act: workers move, harvest food, return food, nurse brood, eat, rest, or reproduce in the no-queen edge case.
- Environment update: trail and recruitment signals diffuse and evaporate. food may regenerate.
- Demography: queen laying and worker reproduction add eggs, brood cohorts advance, mortality is applied, and new adults emerge.

## Design Concepts

- Communication efficiency: one scalar `comm_eff` controls both emission and detection success and also degrades signal persistence.
- Colony versus self prioritization: `colony_priority` reweights `U_colony` against `U_self`, while low energy still makes recovery urgent.
- Division of labor: workers receive a small random role bias that nudges them toward foraging or nursing without hard casts.

## Outputs

- Collapse time
- Food store trajectory
- Total food collected
- Brood and adult production
- Worker population trajectory
- Task allocation mix
- Communication and recruitment success rates
- Path inefficiency per food return
