# Data sources

All values in this directory were transcribed by hand from a public document
that was fetched on 2026-12-31. No value was reconstructed from memory or
adjusted. The source document itself is not redistributed here (see
"Licence / terms").

## data/chena/chena_design_point.csv

Design point of one 200 kW-class PureCycle ORC module (working fluid R134a)
of the Chena Hot Springs geothermal power plant, Alaska.

| Item | Value |
|---|---|
| Author | Gwen Holdmann (Chena Hot Springs / Chena Power) |
| Title | "The Chena Hot Springs 400kW Geothermal Power Plant: Experience Gained During the First Year of Operation" |
| Publication | GRC Transactions, Vol. 31, 2007, pp. 515-519 |
| Publisher | Geothermal Resources Council |
| URL fetched | https://publications.mygeoenergynow.org/grc/1025270.pdf |
| Retrieved | 2026-12-31 |
| Location of the values | p. 516, section "Chena Power Plant Design", lists "Water Design Points" and "Refrigerant Design Points" |
| Working fluid | stated in the text on p. 516 ("HFC134a as the working fluid") |

Every row of the CSV is one printed value, in the units printed in the paper
(degF, US gpm, lbm/s, psia, kW, %). The column `label_in_source` gives the
label next to the value in the paper and `page` the printed page number.

| key | value | unit |
|---|---|---|
| source_T_in | 164 | degF |
| source_T_out | 135 | degF |
| source_flow | 530 | US gpm |
| sink_T_in | 40 | degF |
| sink_T_out | 49 | degF |
| sink_flow | 1614 | US gpm |
| wf_mass_flow | 26.8 | lbm/s |
| p_evap | 232 | psia |
| p_cond | 63.6 | psia |
| turbine_gross_power | 250 | kW |
| pump_power | 40 | kW |
| net_power | 210 | kW |
| thermal_efficiency | 8.2 | % |

The paper introduces these values with the sentence that each power plant
module "has been operating at the following design conditions". They are
therefore published design/operating-point values, not a logged measurement
series, and the paper gives no uncertainties.

A further statement from the same page is used in one test: a completely
reversible cycle working with the same heat-source and heat-sink temperature
glides "would have a thermal efficiency just under 18%".

### Licence / terms

The copy in the GRC Geothermal Library carries a "Notice concerning copyright
restrictions" stating that the document may contain copyrighted material made
available for research, teaching and private study, that it may not be used
for commercial purposes and may not be redistributed. For that reason the PDF
is not included in this repository. Only the thirteen numerical values above
(facts) are transcribed, with full citation.

## Sources that could not be obtained

The following were tried on 2026-12-31 and are not used anywhere in this
repository:

- M. Aneke, B. Agnew, C. Underwood, "Performance analysis of the Chena binary
  geothermal power plant", Applied Thermal Engineering 31 (2011): the open
  copy on HAL (hal-00741184) was blocked by bot protection and the
  Northumbria University repository host did not resolve.
- Chena Power LLC, "400kW Geothermal Power Plant at Chena Hot Springs,
  Alaska", final report for the Alaska Energy Authority (2007): the copy at
  digitalcommons.oit.edu returned HTTP 403.
- Copies of the GRC papers on yourownpower.com and its cache returned no
  readable text or HTTP 404.
