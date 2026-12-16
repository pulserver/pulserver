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

    <div class="sphx-glr-thumbcontainer" tooltip="You run a whole scan with two shipped plugins: gre2d, a 2D gradient echo, and pics, a compressed-sensing reconstruction. The virtual scanner plays the sequence on a phantom. You list the protocol, edit it, scan, and get the image back. The rest of the course replaces each step with your own code.">

.. only:: html

  .. image:: /generated/gallery/01-course/images/thumb/sphx_glr_01_protocol_to_image_thumb.png
    :alt:

  :doc:`/generated/gallery/01-course/01_protocol_to_image`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">1. First scan on the virtual scanner</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="In this lesson you write the gre2d plugin of lesson 1 yourself.">

.. only:: html

  .. image:: /generated/gallery/01-course/images/thumb/sphx_glr_02_three_hooks_thumb.png
    :alt:

  :doc:`/generated/gallery/01-course/02_three_hooks`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">2. Sequence plugin hooks</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="In lesson 2 the operator saw no TE, TR or scan time while editing, and an unreachable TE passed until Scan. A product sequence answers every edit at once. That is evaluate(). This lesson writes the evaluate() of the shipped gre2d, step by step, and ends on the shipped plugin.">

.. only:: html

  .. image:: /generated/gallery/01-course/images/thumb/sphx_glr_03_evaluate_thumb.png
    :alt:

  :doc:`/generated/gallery/01-course/03_evaluate`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">3. Efficient evaluate()</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="On Scan, pulserver designs the whole scan, checks it against the scanner&#x27;s limits, and converts it into what the scanner plays. Lesson 1 did this in one call; here you run each step.">

.. only:: html

  .. image:: /generated/gallery/01-course/images/thumb/sphx_glr_04_scanner_representation_thumb.png
    :alt:

  :doc:`/generated/gallery/01-course/04_scanner_representation`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">4. Safety checks and PulSeg representation</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="In lesson 3 evaluate() designed one TR of a gradient echo and counted the rest. A 3D fast spin echo with a variable refocusing train, the kind of scan a product calls CUBE, SPACE or VISTA, has a TR of one whole echo train, and the train&#x27;s flip angles come from an optimization that takes seconds, too long for every edit of the protocol.">

.. only:: html

  .. image:: /generated/gallery/01-course/images/thumb/sphx_glr_05_fse_evaluate_thumb.png
    :alt:

  :doc:`/generated/gallery/01-course/05_fse_evaluate`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">5. 3D FSE with an approximate evaluate()</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="The scanner sends raw data as an ISMRMRD (MRD) stream: a header, then one acquisition per readout. It knows little about your sequence, so pulserver fills in the rest from the design before your recon plugin sees a readout. You write a plugin that only shows what arrives; lesson 7 reconstructs.">

.. only:: html

  .. image:: /generated/gallery/01-course/images/thumb/sphx_glr_06_reconstruction_plugin_thumb.png
    :alt:

  :doc:`/generated/gallery/01-course/06_reconstruction_plugin`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">6. MRD data received by the recon</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Your plugin now returns an image: first by FFT, then by bartorch&#x27;s compressed sensing. Only recon changes between the two.">

.. only:: html

  .. image:: /generated/gallery/01-course/images/thumb/sphx_glr_07_recon_plugin_thumb.png
    :alt:

  :doc:`/generated/gallery/01-course/07_recon_plugin`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">7. Recon plugin</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Readouts arrive one by one over the whole scan. A product reconstruction whitens, compresses and crops each one as it arrives, so recon only solves, on a much smaller buffer. In pulserver that work is the plugin&#x27;s gadgets. This lesson builds the chain for a 32-channel head coil.">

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

    <div class="sphx-glr-thumbcontainer" tooltip="This tour writes the evaluate() of a 3D gradient echo with pulserver.tools and the layouts of pulserver.design, and checks each value against the whole scan.">

.. only:: html

  .. image:: /generated/gallery/02-tours/images/thumb/sphx_glr_01_evaluation_tools_thumb.png
    :alt:

  :doc:`/generated/gallery/02-tours/01_evaluation_tools`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Evaluation tools on a 3D gradient echo</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="A spiral readout is an arbitrary gradient waveform, and a scanner plays it from a waveform memory of fixed size on each gradient axis. This tour converts a 2D spiral gradient echo for a given memory and sequencer, and plays the cache as the scanner&#x27;s playout would.">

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
