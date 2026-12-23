:orphan:

=====================
Gallery source pages
=====================

.. include:: _gallery_header.md
   :parser: myst_parser.sphinx_


.. raw:: html

  <div id='sg-tag-list' class='sphx-glr-tag-list'></div>


.. raw:: html

    <div class="sphx-glr-thumbnails">

.. thumbnail-parent-div-open

.. thumbnail-parent-div-close

.. raw:: html

    </div>

======
Course
======

.. include:: _gallery_header.md
   :parser: myst_parser.sphinx_


.. raw:: html

  <div id='sg-tag-list' class='sphx-glr-tag-list'></div>


.. raw:: html

    <div class="sphx-glr-thumbnails">

.. thumbnail-parent-div-open

.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Prepare an acquisition and inspect recorded images of a digital phantom from the shipped gre2d sequence and pics reconstruction plugins. The same sequence design and reconstruction interfaces are used on a physical scanner. In subsequent lessons, you will implement the plugins that supply these steps.">

.. only:: html

  .. image:: /generated/gallery/01-course/images/thumb/sphx_glr_01_protocol_to_image_thumb.png
    :alt:

  :doc:`/generated/gallery/01-course/01_protocol_to_image`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">1. From protocol to scanner image</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="A sequence plugin exposes a Pulseq sequence function to the scanner through a protocol and two hooks:">

.. only:: html

  .. image:: /generated/gallery/01-course/images/thumb/sphx_glr_02_three_hooks_thumb.png
    :alt:

  :doc:`/generated/gallery/01-course/02_three_hooks`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">2. Sequence plugin hooks</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="The evaluation hook resolves the protocol and estimates scan time whenever the operator edits a parameter. It can reject a request before the full sequence is generated. This lesson builds an efficient evaluation of the 2D gradient-echo sequence, then compares it with the shipped plugin.">

.. only:: html

  .. image:: /generated/gallery/01-course/images/thumb/sphx_glr_03_evaluate_thumb.png
    :alt:

  :doc:`/generated/gallery/01-course/03_evaluate`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">3. Efficient evaluate()</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Pulserver checks and converts the complete sequence chain before a scan. Although this happens automatically on the scanner, the checks are useful when developing a sequence offline. This lesson shows how to verify the design and inspect its PulSeg representation.">

.. only:: html

  .. image:: /generated/gallery/01-course/images/thumb/sphx_glr_04_scanner_representation_thumb.png
    :alt:

  :doc:`/generated/gallery/01-course/04_scanner_representation`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">4. Safety checks and PulSeg representation</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Lesson 3 evaluated a gradient-echo protocol from a representative repetition. In 3D fast spin echo with variable refocusing angles, a repetition contains an entire echo train, and optimizing its refocusing angles for every protocol edit is computationally expensive.">

.. only:: html

  .. image:: /generated/gallery/01-course/images/thumb/sphx_glr_05_fse_evaluate_thumb.png
    :alt:

  :doc:`/generated/gallery/01-course/05_fse_evaluate`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">5. 3D FSE with an approximate evaluate()</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="The scanner sends raw data as an MRD stream consisting of a header and one acquisition per readout. Pulserver enriches this stream using the Pulseq design before the reconstruction plugin receives it. This lesson examines the MRD metadata and the grouping of readouts into reconstruction units. Lesson 7 uses these units to reconstruct images.">

.. only:: html

  .. image:: /generated/gallery/01-course/images/thumb/sphx_glr_06_reconstruction_plugin_thumb.png
    :alt:

  :doc:`/generated/gallery/01-course/06_reconstruction_plugin`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">6. MRD data received by the recon</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="In this lesson, you write a reconstruction plugin that returns an image. You start with the inverse FFT and then replace the reconstruction hook with a regularized reconstruction from undersampled k-space, using bartorch. The same plugin interface can be used for non-Cartesian data.">

.. only:: html

  .. image:: /generated/gallery/01-course/images/thumb/sphx_glr_07_recon_plugin_thumb.png
    :alt:

  :doc:`/generated/gallery/01-course/07_recon_plugin`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">7. Recon plugin</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Noise prewhitening, coil compression and readout conditioning can operate on each acquisition before it enters the reconstruction buffer. A Pulserver reconstruction plugin specifies these operations as a chain of gadgets. This lesson reconstructs a simulated acquisition with a 32-channel head coil, then demonstrates how plugins share calibration between series of an exam.">

.. only:: html

  .. image:: /generated/gallery/01-course/images/thumb/sphx_glr_08_receive_thumb.png
    :alt:

  :doc:`/generated/gallery/01-course/08_receive`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">8. Per-readout processing with gadgets</div>
    </div>


.. thumbnail-parent-div-close

.. raw:: html

    </div>

=====
Tours
=====

.. include:: _gallery_header.md
   :parser: myst_parser.sphinx_


.. raw:: html

  <div id='sg-tag-list' class='sphx-glr-tag-list'></div>


.. raw:: html

    <div class="sphx-glr-thumbnails">

.. thumbnail-parent-div-open

.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This tour implements protocol evaluation for a 3D gradient echo with pulserver.tools and the RF and gradient layouts of pulserver.design. The evaluated quantities are compared with the complete scan.">

.. only:: html

  .. image:: /generated/gallery/02-tours/images/thumb/sphx_glr_01_evaluation_tools_thumb.png
    :alt:

  :doc:`/generated/gallery/02-tours/01_evaluation_tools`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Evaluation tools on a 3D gradient echo</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Spiral readouts require arbitrary gradient waveforms stored in the scanner&#x27;s finite waveform memory on each gradient axis. This tour converts a 2D spiral gradient echo under specified memory and sequencer constraints and inspects the resulting playout.">

.. only:: html

  .. image:: /generated/gallery/02-tours/images/thumb/sphx_glr_02_waveform_memory_thumb.png
    :alt:

  :doc:`/generated/gallery/02-tours/02_waveform_memory`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Fitting a spiral scan into the waveform memory</div>
    </div>


.. thumbnail-parent-div-close

.. raw:: html

    </div>


.. toctree::
   :hidden:
   :includehidden:


   /generated/gallery/01-course/index.rst
   /generated/gallery/02-tours/index.rst


.. only:: html

  .. container:: sphx-glr-footer sphx-glr-footer-gallery

    .. container:: sphx-glr-download sphx-glr-download-python

      :download:`Download all examples in Python source code: gallery_python.zip </generated/gallery/gallery_python.zip>`

    .. container:: sphx-glr-download sphx-glr-download-jupyter

      :download:`Download all examples in Jupyter notebooks: gallery_jupyter.zip </generated/gallery/gallery_jupyter.zip>`


.. only:: html

 .. rst-class:: sphx-glr-signature

    `Gallery generated by Sphinx-Gallery <https://sphinx-gallery.github.io>`_
