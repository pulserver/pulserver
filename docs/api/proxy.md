# Reconstruction proxy API

The reconstruction computer's service: it receives each series from the
scanner's reconstruction client, enriches it from the sequence that played it,
and runs it on a reconstruction worker.

```{eval-rst}
.. currentmodule:: pulserver.proxy
```

The commands and options are in {doc}`../user-guide/running`; routing, slots
and the queue in {doc}`../explanations/reconstruction-session`; enrichment in
{doc}`../explanations/raw-data`; and the messages and fields of a series in
{doc}`../developer-guide/internals/reconstruction-client`.

## Reconstruction of a series

| Object | Description |
| --- | --- |
| {obj}`~pulserver.proxy.ReconProxy` | TCP MRD server enriching each series and routing it to a reconstruction worker or server. |
| {obj}`~pulserver.proxy.ReconServer` | TCP MRD server reconstructing each series with the plugin its config names. |
| {obj}`~pulserver.proxy.DicomReceiver` | DICOM storage service the images of a series whose client has gone are stored to. |
| {obj}`~pulserver.proxy.LocalReconstruction` | Each series checked, enriched and reconstructed in the calling process, as the proxy's workers do, for a host that starts no processes. |

## Designs

| Object | Description |
| --- | --- |
| {obj}`~pulserver.proxy.Design` | A stored design as the reconstruction side reads it. |
| {obj}`~pulserver.proxy.DesignIntake` | HTTP endpoint receiving pushed designs into the store the proxy reads. |

## Enrichment

| Object | Description |
| --- | --- |
| {obj}`~pulserver.proxy.SequenceTable` | The readouts of a sequence chain as MRD describes them, in play order. |
| {obj}`~pulserver.proxy.enrich_header` | Describe the table's encoding spaces and sequence parameters in an MRD header. |
| {obj}`~pulserver.proxy.enrich_acquisition` | Apply one row of the table to an acquisition, in place. |
