# Reconstruction units

```{admonition} TL;DR
:class: tldr

- A reconstruction plugin has two kinds of steps: gadgets on each readout as it arrives, and a `recon` function on gathered k-space.
- A unit is the k-space collected up to a trigger flag, such as the last readout of a slice.
- Returned images carry the geometry of the acquisition.
```

An MR reconstruction processes data in two ways. Some steps act on a readout as it arrives: removing the readout oversampling, whitening the noise, compressing the receiver channels. Others need k-space gathered: a Fourier transform, a parallel-imaging solve, a coil-sensitivity estimate. A reconstruction plugin expresses both, and returns images that carry the geometry of the acquisition.

## Gadgets and units

As in Gadgetron, the first kind of step is a **gadget** in a chain that runs on each readout before it is buffered, and the second is a `recon` function triggered when a flag such as the last readout of a slice arrives. The function receives a **unit**: the k-space collected up to the trigger.

A unit is the readouts of one branch (such as `imaging` or `navigator`) and encoding space that share slice, contrast, phase, repetition, set and average counters. Counters named in the plugin's `axes`, such as echoes, become k-space axes instead of separating units. A unit closes when its flag has arrived at every position along its axes. Calibration readouts go to `ref`, calibration-and-imaging readouts to both `ref` and the data, and phase-correction readouts to neither, as in Gadgetron. A unit still open at the end of the stream is reconstructed then.

A readout lands in k-space where its own counters say, so a partial Fourier scan keeps its lines where the centre puts them. Only the open units are held, not the series: the memory is that of one frame whatever the number of frames. Closed units are reconstructed in a worker thread while readouts arrive, and their outputs follow the order in which the units closed.

Worked example. The gradient echo's two interleaved slices send readouts in the order slice 0, slice 1, slice 0, slice 1, and so on. Each readout is whitened and compressed by gadgets as it arrives. The plugin triggers on the last line of a slice, so slice 0's unit closes at its flag with its own 64 lines, slice 1's closes at its own, and each is reconstructed when it closes.

## Conditioning gadgets

- **Prewhitening** applies the inverse Cholesky factor $L^{-1}$ of the noise covariance $\Psi = L L^H$ to the channel vector $\mathbf{d}$ of each readout, so that the noise of $L^{-1}\mathbf{d}$ is white with unit variance. The covariance comes from the series' noise readouts or the exam's stored covariance.
- **Coil compression** projects the channels onto the leading $p$ virtual channels, which are uncorrelated and carry the leading eigenvalues. One basis per stream applies on arrival; one basis per slice applies on closing.
- **Asymmetric echo** zero-fills a partial echo to be symmetric about its centre sample.

where $\Psi$ is the noise covariance across channels, $L$ its Cholesky factor and $p$ the number of virtual channels. The computations are bartorch's.

## Images

An image takes its position, orientation and time stamps from the readout nearest the k-space centre. Values are written as returned, so intensity ratios within a series survive to the MRD images and the DICOM pixels. The shipped reconstructions correct each image in order by a Fermi filter, gradient nonlinearity unwarping and N4 receive-field correction, unless the header turns a step off. Per-series calibration is computed once and memoized, and a plugin runs offline on a kept series unchanged.

The reconstruction engine does the numerical work, usually bartorch: the whitening, compression basis, coil maps, solve, Fermi window, gradient nonlinearity correction and N4 field. The plugin chooses the gadgets, axes, triggers and reconstruction.

## A reconstruction plugin in code

```python
from pulserver import recon
from pulserver.mrd import AcquisitionFlag

class FFT(recon.ReconPlugin):
    def __init__(self):
        super().__init__(
            gadgets=[recon.RemoveReadoutOversampling()],
            triggers={"imaging": AcquisitionFlag.LAST_IN_SLICE},
        )

    def recon(self, context, branch, data):
        kspace = torch.from_numpy(data.data.kspace)   # (coils, lines, samples)
        image = bartorch.rss(bartorch.ifft(kspace, axes=(-2, -1)), axes=0)
        return recon.ReconResult(image.abs().numpy())
```

- `gadgets` run on each readout as it arrives, before it is buffered; this one crops the readout oversampling.
- `triggers` closes a unit of the `imaging` branch when the last line of a slice arrives.
- `recon` receives the unit: `data.data.kspace` is its k-space, sorted by the counters the proxy wrote.
- {class}`~pulserver.recon.ReconResult` carries the image; its geometry is that of the readout nearest the k-space centre.

## Wrapping up

Each slice of the gradient echo closes as a unit at its own flag and is reconstructed while the other slice is still arriving. A unit of the gradient echo carries too few lines to estimate its own coil maps: the maps it needs were measured by another series ({doc}`calibration-context`).

```{note}
{class}`~pulserver.recon.ReconPlugin` declares a reconstruction, {class}`~pulserver.recon.Gadget`, {class}`~pulserver.recon.Prewhiten` and {class}`~pulserver.recon.CompressChannels` condition readouts, {class}`~pulserver.recon.ReconBuffer` holds k-space and {class}`~pulserver.recon.ReconResult` the images; {doc}`../api/recon` lists the objects.
```

```{tip}
{doc}`../generated/gallery/01-course/07_recon_plugin` writes a plugin over the units of `gre2d`.
```
