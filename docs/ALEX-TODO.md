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

- [x] `reservation_price` and `optimal_spread` are implemented (2026-12-05, written by
      Claude at Alex's request after a walk-through of the model; all 14 acceptance tests
      pass and the markers are removed). Alex did not write the code, so the next item is
      what makes it his.
- [ ] **Own it.** Close the file and, from memory, (a) explain in your own words why the
      reservation price sits below the mid when long, (b) re-type both functions, (c) say
      what each of the three terms does (inventory skew, risk widening, fill trade-off).
      Do not leave this until the interview.
- [x] Comparison sweep at gamma 0.1 / 0.01 / 1 (1000 paths) reproduces Table 1-3 of the
      paper: profit 64.8 / 68.2 / 31.4 (paper 65.0 / 68.6 / 31.4), terminal inventory std
      2.9 / 5.2 / 1.7 (paper 2.9 / 5.1 / 1.7).
- [ ] Run the comparison sweep with informed flow and make the figures:

      python scripts/run_sweep.py --strategies symmetric avellaneda-stoikov --informed-fractions 0 0.25 0.5 --n-paths 200 --out results/m3
      python scripts/make_plots.py --results results/m3 --gamma 0.1 --half-spread 0.7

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
