# Related projects

| Project | Relationship |
| --- | --- |
| [pypulseqpp](https://github.com/pulserver/pypulseqpp) | Sequence design engine and Pulseq reader and writer. |
| [bartorch](https://github.com/mcencini/bartorch) | Reconstruction engine; also the virtual scanner's NUFFT. |
| [blochsim](https://github.com/pulserver/blochsim) | Differentiable MR signal simulation; the virtual scanner's extended phase graphs. |
| [Pulseq](https://pulseq.github.io/) | Open sequence-file format of every stored design. |
| [ISMRMRD](https://ismrmrd.readthedocs.io/) | Raw-data format and library of the reconstruction side. |
| [python-ismrmrd-server](https://github.com/kspaceKelvin/python-ismrmrd-server) | Reference MRD streaming server; the proxy speaks its protocol, and parts of `pulserver.recon` adapt it. |
| [gadgetron-python](https://github.com/gadgetron/gadgetron-python) | Python interface to Gadgetron; `pulserver.recon` adapts its stream connection. |
| [Gadgetron](https://gadgetron.github.io/) | Reconstruction framework whose acquisition-bucket layout `pulserver.mrd` follows. |
