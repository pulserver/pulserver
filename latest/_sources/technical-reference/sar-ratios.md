# SAR ratios against a reference pulse

`sar_ratios` computes two relative SAR estimates per subsequence from the
transmit coil's virtual observation points (VOPs). The IR cache stores both
values. The interpreter uses them to represent each pulse in the vendor's SAR
calculation ({doc}`../explanations/safety-checks`).

The VOP-based calculation applies only to parallel transmission (pTx): a
multichannel transmit coil is connected and the Pulseq file contains RF shim
events or multichannel RF waveforms. The interpreter then supplies the coil's
VOPs. The vendor's SAR routine is calibrated for a pulse with the coil's
default channel weights. Pulserver therefore expresses the RF exposure of the
subsequence relative to a *reference pulse*: a 1 ms hard 180° pulse with those
default channel weights.

The energy a pulse deposits at VOP $v$ is
$\int \mathbf{b}(t)^H Q_v\, \mathbf{b}(t)\,dt$, with $\mathbf{b}$ the drive of
each transmit channel and $Q_v$ the VOP's matrix. In the head of body model $b$
it is the same integral with that model's head SAR matrix $G_b$. For each
repetition $w$ of a subsequence, `sar_ratios` computes

$$
r_{\mathrm{local}} = \frac{L_{\mathrm{head}}}{L_{\mathrm{local}}} \max_w
\frac{M \max_v E_{v,w}}{N_w \min_b E^{\mathrm{ref}}_{G_b}},
\qquad
r_{\mathrm{head}} = \max_w \max_b \frac{E_{G_b,w}}{N_w\, E^{\mathrm{ref}}_{G_b}},
$$

with $E_{v,w}$ and $E_{G_b,w}$ the energy of the repetition at VOP $v$ and in
the head of body model $b$, $N_w$ the number of pulses it plays,
$E^{\mathrm{ref}}_{G_b}$ the head energy of one reference pulse, $M$ the VOP
file's safety factor, and $L_{\mathrm{head}}$ and $L_{\mathrm{local}}$ the
scanner's head and local SAR limits, `vop_head_limit` and `vop_local_limit`.
The blocks before the first repetition and after the last are included, as
pypulseqpp's SAR check averages over them.

The interpreter uses the shortest interval allowed by the calibration for the
reference pulse: the interval at which its head SAR reaches $L_{\mathrm{head}}$.
This determines the drive scale without measuring transmitted power. At that
scale, assigning a pulse an interval of
$\max(r_{\mathrm{local}}, r_{\mathrm{head}})$ times the reference interval
bounds the estimated peak local SAR by $L_{\mathrm{local}}$ and the estimated
head SAR by $L_{\mathrm{head}}$, subject to the assumptions below. Two
consequences follow:

- a 1 ms hard pulse of 90° counts a quarter of the reference in both terms,
  and a repetition of reference pulses has a head term of 1;
- a scale common to every channel's drive and to the matrices cancels in both
  terms, but the relative channel gains do not.

The minimum reference energy across body models determines the largest drive
scale and therefore bounds the local term across all models. The head term is
evaluated for each body model independently. The bound assumes that the head
SAR used by the interpreter for the reference pulse does not underestimate the
actual value, and that the VOPs and safety factor bound peak local SAR.

The IR cache stores both terms for each subsequence in `pulseg_subseq_info`.
Both terms are zero in the absence of either VOPs or RF. For the vendor's SAR
routine, the interpreter represents each pulse of the subsequence as a reference
pulse with an interval equal to the reference interval multiplied by the larger
of the two ratios.
