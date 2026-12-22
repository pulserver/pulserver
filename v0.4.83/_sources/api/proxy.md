# Reconstruction proxy

The reconstruction proxy receives MRD series, enriches their metadata using
the associated designs, and dispatches them to reconstruction workers or
servers.

```{eval-rst}
.. currentmodule:: pulserver.proxy
```

Command syntax and options are described in {doc}`../user-guide/running`,
routing and worker allocation in {doc}`../explanations/reconstruction-session`,
MRD enrichment in {doc}`../explanations/raw-data`, and the wire protocol in
{doc}`../technical-reference/reconstruction-client`.

## Reconstruction of a series

| Object | Description |
| --- | --- |
| {obj}`~pulserver.proxy.ReconProxy` | TCP MRD server enriching each series and routing it to a reconstruction worker or server. |
| {obj}`~pulserver.proxy.ReconServer` | TCP MRD server that reconstructs each series using the plugin specified in its configuration. |
| {obj}`~pulserver.proxy.DicomReceiver` | DICOM storage service for reconstructed images when the originating reconstruction client is no longer connected. |
| {obj}`~pulserver.proxy.LocalReconstruction` | Series verification, enrichment and reconstruction in the calling process, without launching separate worker processes. |

## Designs

| Object | Description |
| --- | --- |
| {obj}`~pulserver.proxy.Design` | Stored design loaded for reconstruction. |
| {obj}`~pulserver.proxy.DesignIntake` | HTTP endpoint for receiving designs into the reconstruction proxy's design store. |

## Enrichment

| Object | Description |
| --- | --- |
| {obj}`~pulserver.proxy.SequenceTable` | Readout metadata of a Pulseq sequence chain in execution order, expressed using MRD conventions. |
| {obj}`~pulserver.proxy.enrich_header` | Describe the table's encoding spaces and sequence parameters in an MRD header. |
| {obj}`~pulserver.proxy.enrich_acquisition` | Apply one row of the table to an acquisition, in place. |
