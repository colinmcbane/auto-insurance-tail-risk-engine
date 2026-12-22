# Why the per-claim cap is EUR 20M

**What the cap is.** French motor liability cover for bodily injury is
unlimited by law (Code des assurances, art. R211-7). EUR 20M is therefore a
modelling ceiling, not a policy limit. Any part of a claim above EUR 20M is
outside this model's scope. A real insurer would still owe it, or would need
reinsurance to cover it.

**Why a cap is needed.** The fitted tail (xi = 0.823) has infinite variance.
In 10 uncapped batches of 100,000 years, VaR 99.5% ranged from EUR 1.03B to
1.10B and TVaR from EUR 2.70B to 5.86B, so the TVaR never settled. Across
10,000 bootstrap refits, about 7.7% had xi of 1 or more, which means an
infinite average claim without a cap. The parameter-risk capital
(EUR 124.9M) therefore depends on the cap as well.

**Evidence**
- A Marseille court awarded about EUR 12.44M to a road accident victim on
  21 April 2015. The victim's lawyer called it a record.
- A reinsurer study (CCR Re, now Arundo Re, October 2024) covers 2,667
  French road accident victims valued at EUR 1M or more. From 2005 to 2022,
  average valuations grew 4.5% a year as reported, and 2.5% a year after
  removing changes in discount rates and mortality tables.
- Growing the 2015 award over 10.7 years to December 2025:
  12.44 x 1.025^10.7 = EUR 16.2M, and 12.44 x 1.045^10.7 = EUR 19.9M.
- The same study defines a "very severe" group at EUR 12M and above. Its
  four victim profiles average between EUR 14.5M and EUR 17.3M, excluding
  future inflation and annuity increases.

**Limits of this evidence**
- EUR 20M is not a proven maximum. Single claims could exceed it.
- The growth calculation is my own extrapolation from one award. It is
  probably low, because lost earnings and housing were still to be added.
- The largest claim in my data is EUR 8.04M in December 2025 prices.
  Everything between EUR 8M and EUR 20M is extrapolation from the fitted
  tail, supported only by the outside evidence above.
- The benchmarks are per victim, but one accident can injure several people.
  The dataset does not say whether a claim is one victim or one accident, so
  multi-victim accidents are not modelled separately.
- The cap is fixed in December 2025 euros and does not rise in the inflation
  scenarios, which slightly understates their effect.
- Capital is very sensitive to the cap: EUR 45M at a EUR 10M cap, EUR 63M
  at EUR 20M and EUR 102M at EUR 50M (before parameter risk).

**Sources**
- Marseille award, law firm summary:
  https://jmp-avocat-indemnisation.fr/blog-dommages-corporels/plus-grosses-indemnisations-accidents-corporels-france
- Marseille award, news report:
  https://informations.handicap.fr/a-indemnite-accident-route-7663.php
- CCR Re / Arundo Re study, pages 6, 18, 19 and 21:
  https://www.arundore.com/documents/d/arundore/evaluation-des-prejudices-des-victimes-corporelles-graves-en-rc-automobile
- Unlimited bodily injury cover, legal press:
  https://www.dalloz-actualite.fr/breve/transposition-de-5e-directive-europeenne-automobile
- Article R211-7, English translation:
  https://french-business-law.com/french-legislation-art/article-r211-7-of-the-french-insurance-code