# FBCE_HTC

Trained model for the **local flow boiling heat transfer coefficient** of nPFH
(n-perfluorohexane, FC-72) in the NASA Flow Boiling and Condensation Experiment (FBCE)
Flow Boiling Module, in Earth gravity and in microgravity onboard the International
Space Station.

This repository ships the model and the code to run it. **It does not contain the
experimental data.**

---

## Install and run

```bash
pip install -r requirements.txt
python3 predict.py points.csv -o out.csv
```

`python3 predict.py --columns` lists the required inputs. From Python:

```python
import pandas as pd
from fbce_htc import predict

point = dict(
    G=800.0,        # mass velocity,               kg m-2 s-1
    q_w=1.5e5,      # wall heat flux,              W m-2
    xe=-0.10,       # local equilibrium quality,   -
    dT_sub=7.5,     # local subcooling,            K   (0 where xe >= 0)
    P=120.0,        # local pressure,              any unit
    P_crit=1741.6,  # critical pressure,           same unit as P
    Dh=0.00333333,  # hydraulic diameter,          m
    theta=90.0,     # +90 up, -90 down, 0 horizontal bottom-heated, 180 top-heated
    g=9.81,         # gravitational acceleration,  m s-2  (0 in orbit)
    D_Rat=1/3,      # heated / wetted perimeter,   -
    # saturated properties at the local pressure
    rho_f=1562.013, rho_g=15.656, mu_f=3.9547e-4, mu_g=1.189e-5,
    cp_f=1106.432, k_f=0.0621116, sigma=0.00770992, h_fg=83010.04,
)

out = predict(pd.DataFrame([point]))
out.h         # 8743.5  heat transfer coefficient, W m-2 K-1
out.Nu        # 469.2   Nusselt number, what the model actually predicts
out.in_range  # True    False where the point sits outside the fitted envelope
```

You supply the operating conditions **and** the thermophysical properties: the training
data used REFPROP 10.0 at the local saturation pressure, and bundling a property library
would neither reproduce those values nor be a small dependency.

---

## Accuracy

The model predicts log(*Nu*), where *Nu* = *h* *D*<sub>h</sub> / *k*<sub>f</sub>, and
the prediction is exponentiated. Scored on held-out **test runs**:

| | |
|---|---|
| MAPE | 10.69% |
| RMSPE | 17.60% |
| MBE | +1.93% |
| *R*² (on *Nu*) | 0.894 |
| within ±30% | 95.2% |
| within ±50% | 98.7% |

Pooled out-of-fold over all 29,226 measurements, five-fold cross validation grouped by
test run and stratified by gravity environment, channel orientation and heating
configuration. Full detail in `model/model_card.json`.

Grouping by run is what makes that number mean anything. The heat transfer coefficient
is local, so one run contributes many measurements that differ only slightly; dealing
them out at random puts a near-duplicate of each held-out point in the training set and
lowers the reported error for no real reason. On the ISS measurements, dividing at
random instead of by run lowers the reported error from 13.3% to 10.2%.

Two further things to be clear about. The shipped file was refitted on every
measurement, so its error on the training data is not an estimate of its error on yours;
the figures above come from the held-out protocol and are the ones to quote. And the
model was fitted on four campaigns from one facility, so 10.69% describes new runs on
that facility. A model trained on one subcooled ground campaign and tested on the other
gives 18% in one direction and 27% in the other, which is the scale to expect when
moving to different apparatus.

---

## Where it applies

| | |
|---|---|
| Fluid | nPFH / FC-72 |
| Mass velocity | 173 to 3200 kg m⁻² s⁻¹ |
| Wall heat flux | 1.80 × 10⁴ to 5.51 × 10⁵ W m⁻² |
| Local quality | −0.603 to 0.952 |
| Pressure | 102 to 238 kPa |
| Hydraulic diameter | 3.33 mm |
| Heated / wetted perimeter | 1/6 (single-sided) or 1/3 (double-sided) |
| Gravity | 9.81 or 0 m s⁻² |
| Orientation | vertical up (+90°), vertical down (−90°), horizontal bottom-heated (0°), horizontal top-heated (180°) |

`in_range` flags points outside this box. A flag is not a prediction of failure, only a
statement that the accuracy above does not cover it.

**Gravity is the one to watch.** The study behind this model found that a model trained
only in Earth gravity does not transfer to orbit: zero-shot ground-to-ISS error is 64 to
71% depending on the configuration, against 11% in distribution, and removing the gravity-bearing inputs recovers only
a few points of that. The shipped model was fitted on both environments, so it
interpolates between them, but do not read that as evidence that it would extrapolate to
a gravity level it has never seen, such as lunar or Martian.

---

## What is here, and what is not

**Here:** the trained model (`model/catboost_htc.cbm`), the model card recording its
configuration and held-out accuracy, the fourteen dimensionless groups
(`fbce_htc/features.py`), and the predictor.

**Not here:** the experimental measurements, the hyperparameter search, the model
benchmark and the training code. The FBCE database is NASA and Purdue Boiling and
Two-Phase Flow Laboratory experimental data, published through the facility papers cited
below rather than through this repository. The modelling work is described in the paper.
This repository is for prediction only.

---

## Citing

If you use this model, please cite the paper (under review; this line will be updated on
acceptance) and the FBCE facility papers:

- M.F. Mehmood, I. Mudawar, *NuGrav: from black-box models to correlations for local
  flow boiling heat transfer coefficient onboard the International Space Station*, under review.
- I. Mudawar, V.S. Devahdhanush, S.J. Darges, M.M. Hasan, H.K. Nahra, R.
  Balasubramaniam, J.R. Mackey, *Flow boiling in a rectangular channel: Part 1*,
  Int. J. Heat Mass Transf. 207 (2023).
- I. Mudawar, S.J. Darges, V.S. Devahdhanush, *Prediction technique for flow boiling heat
  transfer and critical heat flux in both microgravity and Earth gravity via artificial
  neural networks (ANNs)*, Int. J. Heat Mass Transf. 220 (2024) 124998.

Thermophysical properties: E.W. Lemmon, I.H. Bell, M.L. Huber, M.O. McLinden, NIST
REFPROP 10.0.

---

## License

MIT, see `LICENSE`. The license covers the code and the trained model in this
repository. It does not cover the experimental data, which is not distributed here.
