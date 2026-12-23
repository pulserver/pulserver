# License and notices

The pulserver package is distributed under the
[MIT licence](https://github.com/pulserver/pulserver/blob/main/LICENSE).
Modules adapted from third-party code and unmodified vendored code retain
the applicable copyright and licence notices:

| Component | Adapted in | Licence | Notice |
| --- | --- | --- | --- |
| [gadgetron-python](https://github.com/gadgetron/gadgetron-python) | `pulserver.recon`: the MRD stream connection, readers and writers | MIT | [`LICENSES/gadgetron-python-MIT.txt`](https://github.com/pulserver/pulserver/blob/main/LICENSES/gadgetron-python-MIT.txt) |
| [python-ismrmrd-server](https://github.com/kspaceKelvin/python-ismrmrd-server) | `pulserver.recon`: the message identifiers, the stream capture, and the DICOM converter | MIT | [`LICENSES/python-ismrmrd-server-MIT.txt`](https://github.com/pulserver/pulserver/blob/main/LICENSES/python-ismrmrd-server-MIT.txt) |

The independent virtual scanner container and the BrainWeb fields image include the normal-brain fuzzy tissue model from the
[BrainWeb](https://brainweb.bic.mni.mcgill.ca/) Simulated Brain Database
(McConnell Brain Imaging Centre), downloaded with
[brainweb-dl](https://github.com/paquiteau/brainweb-dl). It also includes coil
field maps and VOPs computed on this model with
[mariepy](https://github.com/pulserver/mariepy). These resources are provided
under BrainWeb's terms of use. Work using them should cite Collins et al.,
IEEE Trans Med Imaging 17:463, 1998, and Kwan et al., IEEE Trans Med Imaging
18:1085, 1999.

The pulserver logo shares the bipolar-gradient mark of the pypulseqpp logo,
which derives from the MIT-licensed
[PyPulseq](https://github.com/imr-framework/pypulseq) wordmark. The SVG artwork
in this repository is maintained as pulserver source material.
