# Alex's to-do list

The parts only Alex can do, roughly in order. Tick them off as you go.

## Before anything else

- [ ] If you wrote anything in the original repo on the other PC (commit `ccc9d50`, for
      example THEORY.md sections 1-2), copy it into this repo by hand. This repo is a
      re-scaffold with an unrelated history, so do not try to merge the two.

## Before M3

- [ ] Read Avellaneda and Stoikov (2008), "High-frequency trading in a limit order book",
      Quantitative Finance 8(3), 217-224. Sections 2 to 4 are the core.
- [ ] Fill in `docs/THEORY.md` from memory, without the paper open:
  - [ ] 1. Model setup
  - [ ] 2. Reservation price
  - [ ] 3. Optimal spread
  - [ ] 4. Intensity / fill model
  - [ ] 5. Why inventory risk matters
  - [ ] 6. Limitations

## M3: the Avellaneda-Stoikov maths

- [ ] Write `reservation_price` and `optimal_spread` in
      `src/mm_sim/strategies/avellaneda_stoikov.py`. Their docstrings list the inputs,
      the outputs and every property the tests check. The formulas are yours to supply.
- [ ] Run `pytest`. A test your code passes shows up as `XPASS(strict)`: delete its
      `@awaiting_m3` marker in `tests/test_avellaneda_stoikov.py`. A wrong answer shows up
      as a normal failure. M3 is done when no marker is left and the suite is green.
- [ ] Run the comparison sweep and make the figures:

      python scripts/run_sweep.py --strategies symmetric avellaneda-stoikov --informed-fractions 0 0.25 0.5 --n-paths 200 --out results/m3
      python scripts/make_plots.py --results results/m3 --gamma 0.1 --half-spread 0.7

- [ ] Compare your gamma = 0.1 numbers (mean PnL, its std, std of terminal inventory)
      with Table 1 of the paper, and be ready to explain any gap.
- [ ] Put the new frontier in `docs/figures/` and update the README figure and caption.

## M5: real data

- [ ] Decide the data source (`docs/ROADMAP.md`, "DECISION NEEDED").
- [ ] Then: a loader implementing `BookSnapshotLoader`, OFI against mid-price changes,
      and the c1/c2 cost fit on real trades and snapshots.

## README and framing (your voice, not generated)

- [ ] Write the README "Limitations" section. It is deliberately the first section.
- [ ] Write the README "Interview Q&A" section.
- [ ] Decide how to frame the re-aim (adverse selection, markouts and a spread/slope cost
      model) when you talk about the project.

## Publish

- [ ] Create an empty repository on GitHub (no README or licence, so there is nothing to
      merge), then from the repo folder:

      git remote add origin https://github.com/<your-username>/mm-sim.git
      git push -u origin main

- [ ] Check that the first CI run (Actions tab) is green: ruff and pytest on Python 3.12.
- [ ] Add a licence file before making the repository public, if you want others to be
      able to reuse the code.
