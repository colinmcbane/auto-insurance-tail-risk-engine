# Hail stress: plan and expectations, written before running

**Question.** Could a model built only on what was known before 2022 have
anticipated the 2022 hail year? And how much capital does clustered hail
add to this portfolio?

**Honesty note.** This is not a blind test. The 2022 outcome is public,
and rough calculations were done to check the inputs before this plan was
written. What is fixed in advance is the method, the inputs, the pass
rules and the expectations below. They will not be changed afterwards.

**Assumption.** The dataset covers liability only, which excludes hail.
I assume the same 678,013 cars also carry hail cover and are hit at the
national average rate.

**Public inputs (France Assureurs)**
- Insured cars, end of 2022: 44.28 million.
- Car storm, hail and snow claims cost: EUR 310M in 2021 (69% of
  premiums), EUR 1,620M in 2022 and EUR 670M in 2023.
- 2022 hail: 496,000 car claims averaging EUR 3,200, about EUR 1.6B.
- 2014, the previous record: about half as many claims, at an average
  cost about 1.6 times lower.

**Method**
- The yearly national cost follows a lognormal distribution.
- Model A uses only pre-2022 events, converted to 2022 prices. Its mean is
  the 2021 cost raised by 6%, the yearly growth implied by the average
  hail claim rising 1.6 times from 2014 to 2022. The 2014 claim count at
  the 2022 average cost is treated as a 1-in-20 year, with 1-in-15 and
  1-in-50 as checks. These rarities are my judgement, not published.
- Model B keeps the same mean but treats 2022 as a 1-in-50 year.
- The 2023 cost is compared as published, without a price adjustment.
- This portfolio pays its share of the national cost, based on cars. For
  the capital test, costs are raised from 2022 to December 2025 prices
  with the repair-cost index used in the rest of the project.
- Clustered hail (one bad year hits everyone) is compared with
  independent hail claims that have the same average cost.
- A reverse stress test finds the share of cars in region R24 that one
  storm would have to damage to cost as much as the whole base capital.

**Pass rules**
- Model A fails if it rates 2022 as rarer than a 1-in-200 year.
- Model B passes if the 2023 cost falls inside its 5% to 95% range.

**Expectations**
1. Clustered hail will add clearly more capital than independent hail with
   the same average cost, because a bad hail year hits many cars at once
   and does not average out.
2. Independent hail will add less than EUR 1M to the EUR 63.3M of base
   capital, because thousands of small separate claims average out.
3. Clustered hail will add less capital than the cost of repeating 2022,
   because the worst hail year and the worst large-claim year rarely
   happen together.

**Sources**
- 2022 hail claims, slide 30:
  https://www.franceassureurs.fr/wp-content/uploads/booklet-conference-de-presse-2023_1.pdf
- Insured cars, page 4:
  https://www.franceassureurs.fr/wp-content/uploads/assurance-automobile-particuliers-2022.pdf
- 2021 and 2022 costs, page 4:
  https://www.mrn.asso.fr/wp-content/uploads/2017/01/france-assureurs-lassurance-des-evenements-naturels-en-2022.pdf
- 2023 cost, page 4:
  https://www.franceassureurs.fr/wp-content/uploads/lassurance-des-evenements-naturels-en-2023.pdf