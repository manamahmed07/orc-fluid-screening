# orc-fluid-screening

Working-fluid screening for subcritical Organic Rankine Cycles (ORC) that
recover power from a sensible low-grade heat source.

## What it does and who it is for

When an ORC is designed for a finite heat source (pressurised hot water,
thermal oil, engine or furnace exhaust at roughly 80-300 C), the fluid with
the highest cycle efficiency is usually not the fluid that delivers the most
power: a higher evaporation temperature improves the efficiency but, through
the evaporator pinch, leaves more heat in the source. The fluids therefore
have to be compared at their own optimum evaporation pressure for the given
source.

`orcscreen` does this comparison. For each candidate fluid it

1. solves the cycle (pump, preheater/boiler/optional superheater, turbine,
   optional recuperator, condenser) with CoolProp properties,
2. finds the largest working-fluid flow that respects the evaporator pinch
   along the whole temperature profile,
3. optimises the evaporation pressure for maximum net power, and
4. reports net power, first- and second-law efficiency, source outlet
   temperature, pressures, turbine volume-flow ratio, wet/dry expansion and a
   sub-atmospheric condenser flag in a ranked table (text and CSV).

It is intended for energy and process engineers doing first-pass fluid
selection and feasibility studies for waste-heat or geothermal ORC units, and
for teaching. It is a thermodynamic screening tool, not a design tool: see
[Limitations](#limitations).

## Install

Requires Python >= 3.10 with `numpy`, `scipy` and `CoolProp`.

```
git clone https://github.com/manamahmed07/orc-fluid-screening.git
cd orc-fluid-screening
pip install -e .            # library and the orc-screen command
pip install -e .[dev]       # adds pytest
pip install -e .[plot]      # adds matplotlib for the example plots
```

## Quick start

### Command line

The CLI uses deg C, kg/s, kJ/(kg K) and K differences.

```
orc-screen --source-temp 150 --source-flow 10 --source-cp 4.18 --cond-temp 30
```

Output of this command (10 kg/s of water at 150 C, condensing at 30 C,
defaults: pinch 10 K, turbine efficiency 0.80, pump efficiency 0.70,
saturated turbine inlet, dead state 25 C):

```
ORC working-fluid screening (subcritical, maximum net power)
Source: 150.0 C, 10 kg/s, cp 4.18 kJ/kg-K | exergy 861.4 kW at T0 = 25.0 C
Cycle: T_cond 30.0 C, pinch 10 K, superheat 0 K, eta_turbine 0.8, eta_pump 0.7, recuperator eff. 0

 # Fluid           W_net  eta_th  eta_II  T_s,out  T_evap  p_evap  p_cond    VFR  Turbine exit      m_wf  Notes
                      kW       %       %        C       C     bar     bar      -                    kg/s
---------------------------------------------------------------------------------------------------------------
 1 R1234ze(E)      441.4   10.61    51.2     50.5   104.0   32.71   5.783    8.6  wet x=0.978      23.31  p_evap=0.9pc
 2 R134a           426.0    9.77    49.4     45.7    95.8   36.53   7.702    6.8  wet x=0.908      25.02  p_evap=0.9pc
 3 Isobutane       367.9   10.72    42.7     67.9    92.8   17.35   4.047    4.9  dry +16.2 K       8.67  -
 4 R245fa          356.2   10.72    41.4     70.5    89.5    9.94   1.781    5.9  dry +17.5 K      14.49  -
 5 n-Butane        353.5   10.69    41.0     70.9    89.5   12.37   2.834    4.7  dry +17.2 K       7.61  -
 6 R1233zd(E)      346.4   10.79    40.2     73.2    88.1    7.99   1.553    5.3  dry +15.5 K      14.23  -
 7 Isopentane      345.3   10.58    40.1     71.9    87.5    5.47   1.092    5.1  dry +24.3 K       7.59  -
 8 n-Pentane       342.4   10.64    39.7     73.0    87.1    4.39   0.820    5.4  dry +23.5 K       7.12  p_cond<1atm
 9 Cyclopentane    327.2   11.03    38.0     79.0    85.6    2.92   0.514    5.3  dry +12.0 K       6.31  p_cond<1atm
10 Toluene         322.3   11.07    37.4     80.4    84.9    0.46   0.049    8.4  dry +11.7 K       6.11  p_cond<1atm
```

How to read it:

| Column | Meaning |
|---|---|
| `W_net` | net cycle power, turbine minus working-fluid pump |
| `eta_th` | `W_net / Q_in` |
| `eta_II` | `W_net /` source exergy at inlet relative to the dead state `T0` |
| `T_s,out` | source outlet temperature |
| `T_evap`, `p_evap`, `p_cond` | optimum evaporation temperature/pressure, condensing pressure |
| `VFR` | turbine outlet/inlet volume-flow ratio |
| `Turbine exit` | `wet x=...` (vapour quality) or `dry +... K` (superheat above condensing temperature); a trailing `*` means the outlet is dry but the expansion line passes through the two-phase region |
| `Notes` | `p_cond<1atm`: condenser below atmospheric pressure; `p_evap=0.9pc`: optimum sits on the 0.9 p_crit limit; `T_evap=T_src-pinch`: optimum sits on the source-temperature limit; `src-out limit`: the source outlet temperature limit, not the pinch, sets the flow |

In this example the two fluids with the lowest critical temperatures rank
first, but both are limited by the 0.9 p_crit bound and both end the
expansion in the two-phase region, which the constant turbine efficiency used
here does not penalise. The table is meant to make such trade-offs visible,
not to pick a winner automatically.

Further options: `--pinch`, `--superheat`, `--subcooling`, `--eta-turbine`,
`--eta-pump`, `--recuperator`, `--source-min-out-temp`, `--dead-state-temp`,
`--fluids` (any CoolProp pure-fluid names; quote names containing parentheses,
e.g. `"R1233zd(E)"`) and `--csv FILE`. Fluids that
CoolProp does not know or that cannot operate at the conditions are listed
under `Skipped:` with the reason. `python -m orcscreen` is equivalent to
`orc-screen`.

### Python

The library uses SI units (K, Pa, kg/s, J/(kg K), W).

```python
from orcscreen import CycleParameters, HeatSource, optimise_evaporation_pressure, solve_cycle

# 1) Specific cycle: ideal steam Rankine cycle, 3 MPa / 350 C / 75 kPa
ideal = CycleParameters(eta_pump=1.0, eta_turbine=1.0)
c = solve_cycle("Water", 3.0e6, p_cond=75.0e3, T_turbine_in=623.15, params=ideal)
print(f"eta_th = {100 * c.eta_thermal:.2f} %, w_net = {c.w_net / 1e3:.1f} kJ/kg, "
      f"q_in = {c.q_in / 1e3:.1f} kJ/kg, x4 = {c.turbine_exit_quality:.4f}")

# 2) ORC on a heat source: 10 kg/s hot water at 150 C, condensing at 30 C
source = HeatSource(m_dot=10.0, cp=4180.0, T_in=423.15)
opt = optimise_evaporation_pressure("R245fa", source, T_cond=303.15, pinch=10.0)
r = opt.result
print(f"p_evap = {opt.p_evap / 1e5:.2f} bar, W_net = {r.W_net / 1e3:.1f} kW, "
      f"eta_th = {100 * r.eta_thermal:.2f} %, eta_II = {100 * r.eta_second_law:.1f} %, "
      f"source out = {r.T_source_out - 273.15:.1f} C, m_wf = {r.m_dot_wf:.2f} kg/s")
```

```
eta_th = 26.02 %, w_net = 710.0 kJ/kg, q_in = 2728.6 kJ/kg, x4 = 0.8861
p_evap = 9.94 bar, W_net = 356.2 kW, eta_th = 10.72 %, eta_II = 41.4 %, source out = 70.5 C, m_wf = 14.49 kg/s
```

`screen_fluids(source, T_cond, ...)` returns the ranked result;
`format_table(result)` and `write_csv(result, path)` render it.
`evaporator_profile(source, cycle, m_dot_wf)` returns the T-Q profile of the
evaporator for plotting or checking. `rate_orc(fluid, source, p_evap,
m_dot_wf, p_cond=...)` rates a known operating point of an existing plant
(mass flow given, pinch computed); `orcscreen.units` converts degF, psia,
lbm/s and US gpm to SI.

### Examples

```
python examples/01_hot_water_screening.py
python examples/02_exhaust_gas_recuperator.py
python examples/real_case.py
```

`real_case.py` is described under
[Test against real data](#test-against-real-data).

The first reproduces the table above, prints the state points of the best
dry-expanding fluid and writes a CSV file and a T-Q diagram to
`examples/output/`. The second compares four cases for a 300 C exhaust-gas
source (with/without recuperator, with/without a 120 C stack-temperature
limit). Its summary output is:

```
Net power [kW] / thermal efficiency [%] / source outlet temperature [C]
A: no limit, no recuperator   B: no limit, recuperator 0.8
C: outlet >= 120 C, no recup. D: outlet >= 120 C, recuperator 0.8

Fluid                        case A                case B                case C                case D
Toluene         205.7 / 18.7 /  100   205.7 / 20.5 /  118   199.9 / 20.2 /  120   205.6 / 20.8 /  120
Cyclopentane    238.8 / 20.6 /   89   238.8 / 22.8 /  110   204.1 / 20.6 /  120   226.6 / 22.9 /  120
n-Pentane       218.3 / 16.7 /   62   220.8 / 19.4 /   94   165.1 / 16.7 /  120   192.5 / 19.4 /  120
Isopentane      207.7 / 15.9 /   62   211.8 / 18.5 /   92   157.1 / 15.9 /  120   183.4 / 18.5 /  120
R1233zd(E)      194.5 / 14.9 /   62   196.0 / 15.4 /   69   147.2 / 14.9 /  120   153.3 / 15.5 /  120
R245fa          179.3 / 13.7 /   62   181.8 / 14.4 /   70   135.6 / 13.7 /  120   142.6 / 14.4 /  120
```

Cases A and B show that, without a limit on the source outlet temperature, a
recuperator raises the efficiency but hardly the power: when the pinch is at
the bubble point the admissible working-fluid flow does not depend on the
evaporator inlet temperature, so the recuperated heat simply stays in the
source. With a stack-temperature limit (C, D) the recovered heat is capped
and the efficiency gain becomes power.

## Method

### Cycle (per kg of working fluid)

State points: 1 condenser outlet (saturated or subcooled liquid), 2 pump
outlet, 2r recuperator cold-side outlet (evaporator inlet), 3 turbine inlet
(saturated or superheated vapour), 4 turbine outlet, 4r recuperator hot-side
outlet (condenser inlet). Evaporation at `p_evap`, condensation at
`p_cond = p_sat(T_cond)`; no pressure drops.

```
pump          h2    = h1 + [h(p_evap, s1) - h1] / eta_pump
turbine       h4    = h3 - eta_turbine * [h3 - h(p_cond, s3)]
recuperator   q_rec = eps * min[ h4 - h(p_cond, T_hot,min),  h(p_evap, T_cold,max) - h2 ]
              h2r   = h2 + q_rec ,   h4r = h4 - q_rec
evaporator    q_in  = h3 - h2r
condenser     q_out = h4r - h1
net work      w_net = (h3 - h4) - (h2 - h1)
efficiency    eta_th = w_net / q_in
volume ratio  VFR   = rho3 / rho4
```

In the recuperator, `T_hot,min = max(T2, T_cond)` (the vapour may be cooled
to the cold inlet temperature but is not allowed to condense) and
`T_cold,max = min(T4, T_evap)` (the liquid is not allowed to boil). The
recuperator is inactive when the turbine outlet is two-phase.

The expansion is classified from the vapour quality at the turbine outlet and
at eight intermediate pressures along the line
`h(p) = h3 - eta_turbine [h3 - h(p, s3)]`: `dry`, `wet` (two-phase outlet) or
`wet-intermediate` (dry outlet, two-phase in between; this occurs for
retrograde fluids expanded from saturated vapour close to the critical
point).

Properties are taken from CoolProp's Helmholtz-energy equations of state, so
any CoolProp pure fluid, including water, can be used.

### Heat-source coupling

The source is a stream with constant heat capacity rate `C = m_s cp_s` in
counter-flow with the working fluid. At the location where the working fluid
has enthalpy `h`, the source temperature is

```
T_s(h) = T_s,in - m_wf (h3 - h) / C
```

The pinch condition `T_s(h) - T_wf(h) >= dT_pinch` for all `h` in
`[h2r, h3]` gives the largest admissible flow directly:

```
m_wf = C * min over h of [ (T_s,in - dT_pinch - T_wf(h)) / (h3 - h) ]
```

The minimum is evaluated on a discretised working-fluid T-h profile (40
intervals in the preheater, the bubble point, the dew point and 10 intervals
in the superheater) and refined with a bounded scalar minimisation around the
best node. This finds pinch points inside the preheater, which occur at high
reduced pressure where the liquid heat capacity rises steeply, and at the
cold end, in addition to the usual bubble-point pinch. If a minimum source
outlet temperature is given, `m_wf <= C (T_s,in - T_s,out,min) / (h3 - h2r)`
is applied as well. Then

```
T_s,out = T_s,in - m_wf (h3 - h2r) / C
W_net   = m_wf w_net
Ex_in   = C [ (T_s,in - T0) - T0 ln(T_s,in / T0) ]
eta_II  = W_net / Ex_in
```

`eta_II` is referred to the total exergy of the source stream at its inlet,
so it penalises both cycle irreversibility and heat left in the source. The
CSV file also contains `eta_second_law_used = W_net / (Ex_in - Ex_out)`.

### Optimisation

For every fluid the evaporation pressure is searched in

```
p_lo = 1.01 p_cond
p_hi = min[ 0.9 p_crit ,  p_sat(T_s,in - dT_pinch - dT_superheat) ]
```

`W_net(p_evap)` is evaluated on 25 pressures spaced uniformly in evaporation
temperature; the best point is refined between its neighbours with
`scipy.optimize.minimize_scalar(method="bounded")`. The coarse scan is there
because `W_net(p_evap)` has kinks where the pinch location changes and is not
always concave near the upper bound.

## Validation

All checks below are in `tests/` and run with `python -m pytest`
(98 tests, under 20 s on the development machine).

| Test | Benchmark | Reference value | Computed | Difference |
|---|---|---|---|---|
| `test_cengel_example_10_1_ideal_steam_rankine` | Cengel & Boles, Example 10-1: ideal Rankine cycle, steam, 3 MPa, 350 C, condenser 75 kPa | eta_th = 26.0 % | 26.02 % | 0.02 percentage points |
| | | w_net = 710.0 kJ/kg | 710.0 kJ/kg | < 0.1 kJ/kg |
| | | q_in = 2728.6 kJ/kg | 2728.6 kJ/kg | < 0.1 kJ/kg |
| | | x4 = 0.8861 | 0.8861 | < 0.0001 |
| `test_cengel_example_10_3_ideal_steam_rankine` | Cengel & Boles, Example 10-3: condenser 10 kPa; (a) 3 MPa, 350 C; (b) 3 MPa, 600 C; (c) 15 MPa, 600 C | 33.4 %, 37.3 %, 43.0 % | 33.44 %, 37.26 %, 43.03 % | <= 0.04 percentage points |
| `test_exergy_rate_matches_carnot_integral` | `Ex = integral of C (1 - T0/T) dT` by numerical quadrature | - | - | relative 1e-10 |
| `test_mass_flow_closed_form_for_bubble_point_pinch` | closed form `m = C (T_s,in - dT - T_evap) / (h_g - h_f)` evaluated with CoolProp's high-level interface | - | - | relative 1e-9 |
| `test_cycle_against_independent_propssi_calculation` | R245fa cycle recomputed state by state with `PropsSI` | - | - | relative 1e-9 |
| `test_first_law_closure` | `q_in - q_out = w_net` for 11 fluids, with and without recuperator | - | - | relative 1e-12 |
| `test_system_energy_and_efficiency_bounds` | `Q_in - Q_out = W_net`; `eta_th` below Carnot between source inlet and condensing temperature; `0 < eta_II < 1` (7 fluids) | - | - | pass |
| `test_pinch_respected_along_profile` | minimum temperature difference on an independent, finer T-Q profile (600/50/150 intervals) for 9 fluid/source cases | `>= dT_pinch` | worst case `dT_pinch - 6e-14 K` | pass at 1e-3 K tolerance |
| `test_preheater_pinch_is_found_near_critical_pressure` | R134a at 0.9 p_crit on 150 C water: a bubble-point-only pinch check would give 29.9 kg/s and a temperature cross of 6.9 K; the profile-based result is 25.0 kg/s with a 10.0 K minimum | - | - | pass |
| `test_optimum_inside_bounds_and_not_below_grid` | optimum within `(p_cond, 0.9 p_crit]` and not below the best of 31 independently spaced pressures (11 fluid/source cases) | - | - | pass |

The steam reference values are from the textbook's steam tables; the small
differences come from the IAPWS-95 formulation used by CoolProp.

The checks above are textbook and internal-consistency checks. The only
comparison with a real ORC is the single published design point in the next
section; there is no comparison with a logged measurement series.

## Test against real data

`tests/test_real_data.py` and `examples/real_case.py` compare the model with
the published design point of one PureCycle ORC module (working fluid R134a,
200 kW class) of the Chena Hot Springs geothermal power plant in Alaska.

Source of the data: G. Holdmann, "The Chena Hot Springs 400kW Geothermal
Power Plant: Experience Gained During the First Year of Operation", GRC
Transactions, Vol. 31, 2007, p. 516 ("Water Design Points" and "Refrigerant
Design Points"), fetched on 2026-12-31 from the GRC Geothermal Library. The
thirteen printed values are transcribed in
`data/chena/chena_design_point.csv`; `data/SOURCES.md` gives the citation,
URL and terms. The paper itself is not redistributed.

Reported values used as model inputs: heat source 164 F and 530 gpm of
geothermal water, R134a flow 26.8 lbm/s, evaporator/turbine inlet pressure
232 psia, condenser/turbine exit pressure 63.6 psia.

Inputs the paper does not give, and what was assumed for them:

| Not reported | Assumption |
|---|---|
| Turbine inlet temperature | saturated vapour at 232 psia (no superheat) |
| Condenser outlet state | saturated liquid (no subcooling) |
| Turbine isentropic efficiency | 0.80, the package default |
| Pump efficiency | 0.70, the package default |
| Pressure drops, generator and motor losses | none |
| Meaning of "turbine gross power" | compared with the model's turbine shaft power |
| Water properties | pure water from CoolProp; gpm converted with the density at the stream inlet temperature, cp at the mean temperature |

The defaults were in the code before the data were obtained and nothing was
adjusted afterwards. Output of `python examples/real_case.py`:

```
Chena Hot Springs PureCycle module (R134a), design point of Holdmann (2007), p. 516
inputs: source 73.33 C, 32.63 kg/s, cp 4187 J/kg-K; p_evap 15.996 bar, p_cond 4.385 bar, m_wf 12.156 kg/s
assumed: saturated turbine inlet, eta_turbine 0.8, eta_pump 0.7, no pressure drops

Quantity                                      reported  computed   diff %
-------------------------------------------------------------------------
Turbine gross power [kW]                         250.0     251.4     +0.6
Pump power [kW]                                   40.0      16.0    -59.9
Net power [kW]                                   210.0     235.4    +12.1
Thermal efficiency [%]                            8.20      9.27    +13.1
Evaporator duty, = reported net/eta [kW]        2561.0    2538.5     -0.9
Evaporator duty, reported water side [kW]       2201.3    2538.5    +15.3
Condenser duty, reported water side [kW]        2138.5    2303.1     +7.7
Source temperature drop [K]                       16.1      18.6    +15.3
Source outlet temperature [F]                    135.0     130.6           (-2.5 K)

Implied by the reported data (saturated turbine inlet assumed):
  turbine isentropic efficiency (gross/isentropic) 0.795
  pump efficiency (isentropic/reported power)       0.281
  evaporator pinch at the reported flows            2.8 K at the bubble point
  evaporation / condensing temperature              57.9 C / 11.7 C (cooling water leaves at 9.4 C)
  net power with the reported pump power            211.4 kW (efficiency 8.33 %)
  reversible efficiency between the reported glides 17.2 %  (paper: 'just under 18%')
```

The first four rows and the source outlet temperature compare printed values
with model results. The three duty rows compare the model with values
derived here from printed values (net power divided by efficiency; water
flow times cp times temperature change), so their "reported" column is not
printed in the paper.

Discussion:

- **Turbine power** agrees within 1 %. This depends on the assumed
  efficiency of 0.80; the reported gross power corresponds to an isentropic
  efficiency of 0.795 if the inlet is saturated vapour. The paper does not
  say whether "gross power" is shaft or electrical power, and the inlet
  superheat is unknown: with 5 K of superheat the computed gross power would
  be 260.7 kW (+4.3 %). One matching point does not validate the default
  turbine efficiency.
- **Pump power is not reproduced**: 16.0 kW computed against 40 kW reported.
  The reported value corresponds to an overall pump efficiency of about 0.28
  relative to the isentropic work between the two reported pressures. The
  model has a constant isentropic efficiency, no pressure drop between pump
  and turbine inlet and no motor or drive losses; which of these explains
  the gap cannot be determined from the paper.
- **Net power and efficiency** are overpredicted by 12 % and 1.07 percentage
  points, which is the pump discrepancy carried through. With the reported
  pump power in place of the computed one the net power is 211.4 kW (+0.7 %)
  and the efficiency 8.33 % against 8.2 %. For low-temperature cycles, where
  pump work is a large fraction of turbine work, `eta_pump` should be set to
  a realistic overall value rather than left at the default.
- **Heat duties**: the computed evaporator duty agrees within 1 % with the
  duty implied by the reported net power and efficiency, so the reported
  efficiency is consistent with a saturated-inlet cycle at the reported
  pressures and refrigerant flow. The reported water-side values (530 gpm,
  164 to 135 F) give a duty 14 % lower. The printed design values are
  therefore not mutually consistent at that level (the two water-side duties
  differ by only 63 kW, while 210-250 kW of power leave the cycle), and a
  model that closes the energy balance cannot match both: it predicts a
  source outlet 2.5 K below the reported one.
- **Feasibility**: at the reported flows the model finds no temperature
  cross; the implied evaporator pinch is 2.8 K and the condensing temperature
  is 2.2 K above the reported cooling-water outlet.
- **What this does not test**: the pinch-based mass flow and the pressure
  optimiser. The plant's design point is not the model's maximum-power
  optimum. For the same source, condensing temperature and a 2.8 K pinch the
  optimiser chooses 155 psia and twice the refrigerant flow, cooling the
  water to 99 F for 335 kW. The real design was constrained by existing
  hardware and cost, which the model does not represent.
- The comparison is one design point from one paper, without stated
  uncertainties. It is not a measurement series.

Sources that were tried and could not be obtained (and are therefore not
used): Aneke, Agnew and Underwood, "Performance analysis of the Chena binary
geothermal power plant", Applied Thermal Engineering, 2011 (open copy
blocked, repository host unreachable) and the 2007 project final report for
the Alaska Energy Authority (HTTP 403). Details are in `data/SOURCES.md`.

## Limitations

- Subcritical cycles with pure fluids only. The evaporation pressure is
  capped at 0.9 p_crit; transcritical cycles and zeotropic mixtures are not
  modelled. Several fluids reach this cap on hot sources (flagged in the
  table), which means a different fluid or cycle type should be considered.
- The heat source has a constant specific heat and no phase change. For
  exhaust gas over a wide temperature range use a mean cp.
- No pressure drops, no heat losses, no generator or mechanical losses. Net
  power is the cycle shaft power; feed-pump motor losses and the power of
  cooling-water pumps, air-cooler fans and source-side fans are not deducted.
  In the comparison with the Chena design point the pump power was
  underpredicted by 60 % and the net power overpredicted by 12 % for this
  reason.
- The condenser is represented by a fixed condensing temperature. The heat
  sink (cooling-water flow, approach, pinch) is not modelled.
- Turbine and pump isentropic efficiencies are constants. They do not depend
  on fluid, volume-flow ratio, size or wetness, so wet expansion and very
  high volume-flow ratios are reported but not penalised.
- Superheat is a fixed input, not an optimisation variable.
- Maximum net power is the only objective. Heat-exchanger area, turbine
  size and cost are not evaluated; the thermodynamic optimum is generally
  not the economic optimum.
- Thermal stability, flammability, toxicity and environmental properties
  (GWP, ODP) of the fluids are not assessed and no such data are included.
  In particular the model will happily evaluate a fluid on a source hotter
  than the fluid tolerates.
- Property accuracy is that of the CoolProp equations of state; uncertainty
  is larger close to the critical point, where several optima lie.
- The expansion-line check uses the overall isentropic efficiency for every
  partial expansion and eight intermediate pressures; it is an indicator,
  not a turbine model.
- The optimiser combines a 25-point scan with a local refinement. A maximum
  narrower than the scan spacing could be missed (`n_grid` is adjustable).
- `eta_II` is bounded by 1 only if the dead-state temperature does not
  exceed the condensing temperature.

## References

- Y. A. Cengel, M. A. Boles, *Thermodynamics: An Engineering Approach*,
  McGraw-Hill (Examples 10-1 and 10-3, chapter "Vapor and Combined Power
  Cycles"; example numbers as in the 8th edition, 2015).
- G. Holdmann, "The Chena Hot Springs 400kW Geothermal Power Plant:
  Experience Gained During the First Year of Operation", *GRC Transactions*,
  Vol. 31, 2007.
- I. H. Bell, J. Wronski, S. Quoilin, V. Lemort, "Pure and Pseudo-pure Fluid
  Thermophysical Property Evaluation and the Open-Source Thermophysical
  Property Library CoolProp", *Industrial & Engineering Chemistry Research*,
  2014.
- W. Wagner, A. Pruss, "The IAPWS Formulation 1995 for the Thermodynamic
  Properties of Ordinary Water Substance for General and Scientific Use",
  *Journal of Physical and Chemical Reference Data*, 2002.
- B. Saleh, G. Koglbauer, M. Wendland, J. Fischer, "Working fluids for
  low-temperature organic Rankine cycles", *Energy*, 2007.
- S. Quoilin, M. Van Den Broek, S. Declaye, P. Dewallef, V. Lemort,
  "Techno-economic survey of Organic Rankine Cycle (ORC) systems",
  *Renewable and Sustainable Energy Reviews*, 2013.
- E. Macchi, M. Astolfi (eds.), *Organic Rankine Cycle (ORC) Power Systems:
  Technologies and Applications*, Woodhead Publishing, 2017.

## License

MIT, see [LICENSE](LICENSE).

## Citation

See [CITATION.cff](CITATION.cff).
