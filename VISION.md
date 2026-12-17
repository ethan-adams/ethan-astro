# Parallax: vision

Captured 2026-12-03 from Ethan. Canonical. Later work breaks down from this without re-asking.

## Goal
Find genuinely new, interesting things in existing public astronomy data, with real scientific
rigor, and report them through real channels. No concept or problem is off limits.

## Second goal
Groom Ethan into a professional astronomer. He can do the physics. He is a visual learner:
**everything must be visualizable.** Every step, method and result gets a plot or diagram
he can look at, plus a short "what to notice" caption.

## How we work
- Claude drives execution end to end (subagents, other models, parallel sessions all allowed).
- Ethan is brought in to help and kept informed: visual artifacts explain what is happening
  and what is interesting, not walls of text.
- Not a content channel. No "paper summary" output. Discovery and learning only.
- No monthly costs. Free archives (ESA Gaia, MAST, IRSA, CDS) and local compute (M4, 16 GB,
  very little free disk, so query remotely and cache small subsets only).

## Rigor contract (non-negotiable)
1. Reproduce before discovering: our pipeline must recover the official published answers
   on known objects before we trust it on unknown ones.
2. Injection-recovery: plant fake signals in real data and measure the hit rate. That number
   is a gate.
3. Pre-register: write the hypothesis, sample and pass threshold in docs/ BEFORE looking.
4. Control for searching a lot: calibrated false-alarm rates, look-elsewhere correction.
5. Kill candidates first: cross-match known catalogs (SIMBAD, VSX, Exoplanet Archive, TOI,
   Gaia NSS), check instrument artifacts and neighbours. An adversarial reviewer agent tries
   to kill each candidate before Ethan sees it.
6. Every number in a doc comes from a script in this repo that anyone can re-run.

## Where results go
ExoFOP (community planet candidates), AAVSO VSX (variables), TNS (transients), MPC (solar
system), Research Notes of the AAS (short papers), arXiv once we have a professional
co-author. Plan to bring in a professional astronomer at the first real candidate.

## Current focus (2026-12)
Gaia DR4, released 2026-12-02: 5.5 years, ~2.8 billion sources, first release with
per-observation (epoch) data. The first-look window is now.
