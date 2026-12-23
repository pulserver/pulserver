# Related projects

| Project | Relationship |
| --- | --- |
| [pypulseqpp](https://github.com/pulserver/pypulseqpp) | Sequence design engine and Pulseq reader and writer. |
| [pulserver-virtual-scanner](https://github.com/pulserver/pulserver-virtual-scanner) | Simulated acquisitions and console using the Pulserver interfaces. |
| [bartorch](https://github.com/mcencini/bartorch) | Numerical reconstruction engine and NUFFT implementation for the virtual scanner. |
| [blochsim](https://github.com/pulserver/blochsim) | Differentiable MR signal simulation, including extended phase graphs for the virtual scanner. |
| [Pulseq](https://pulseq.github.io/) | Open file format used for the Pulseq sequence representation of stored designs. |
| [ISMRMRD](https://ismrmrd.readthedocs.io/) | Library and format for MRD data exchange and reconstruction. |
| [python-ismrmrd-server](https://github.com/kspaceKelvin/python-ismrmrd-server) | Reference MRD streaming server; Pulserver's proxy implements its protocol and parts of `pulserver.recon` are adapted from it. |
| [gadgetron-python](https://github.com/gadgetron/gadgetron-python) | Python interface to Gadgetron; the stream connection in `pulserver.recon` is adapted from it. |
| [Gadgetron](https://gadgetron.github.io/) | Reconstruction framework; the acquisition-bucket layout in `pulserver.mrd` follows its conventions. |
