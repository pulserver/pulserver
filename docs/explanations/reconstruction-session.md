# Reconstruction session

```{admonition} TL;DR
:class: tldr

- Each acquired series is reconstructed independently on the scanner's reconstruction computer.
- Reconstruction can proceed during acquisition.
- When computational resources are temporarily unavailable, reconstruction can be deferred automatically.
```

## Acquisition and reconstruction

As data become available during acquisition, the scanner's reconstruction
client sends them to the reconstruction proxy. The proxy enriches the MRD
stream with information from the executed sequence and passes it to the
selected reconstruction plugin.

Reconstruction may begin before the acquisition has finished. For example, in
a multislice acquisition, individual slices can be reconstructed as soon as
their corresponding k-space data are complete.

The reconstructed images are returned to the scanner after the successful
completion of the acquisition. If the acquisition is interrupted, its
reconstruction output is discarded.

## Concurrent reconstructions

Each series is reconstructed in a separate process. Multiple series can
therefore be reconstructed concurrently, subject to the available memory and
computational resources.

When these resources are temporarily unavailable, incoming data are normally
buffered on disk and reconstructed when resources become available.

For prospective motion correction, the reconstruction must provide pose
estimates to the scanner during acquisition. Only one such reconstruction
can run at a time on the reconstruction computer. These series bypass the
deferred reconstruction queue and wait for an available reconstruction slot
instead.

Reconstruction processes belonging to the same exam can share calibration
data through the exam cache, as described in {doc}`calibration-context`.

**Further reading:** The {doc}`reconstruction proxy technical reference <../developer-guide/internals/reconstruction-proxy>`
describes the streaming protocol, worker management and scheduling mechanisms.
