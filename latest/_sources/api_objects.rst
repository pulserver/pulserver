:orphan:

API object index
================

The stub page of every documented object. The API pages carry the same
object lists as tables, each entry linking the stub this page writes;
writing them here keeps them out of the toctree the sidebar is built
from.

.. currentmodule:: pulserver.design

.. autosummary::
   :toctree: generated
   :nosignatures:

   SequencePlugin
   Evaluation
   Protocol
   load_sequence_plugin
   load_exam
   DesignPeriod
   design_period
   set_recon_parameters
   RfLayout
   GradLayout
   GradRepetition
   Float
   Int
   Choice
   Flag

.. currentmodule:: pulserver.host

.. autosummary::
   :toctree: generated
   :nosignatures:

   answer_design_call
   DesignStore
   prune
   design_id

.. currentmodule:: pulserver.protocol

.. autosummary::
   :toctree: generated
   :nosignatures:

   format_listing
   parse_listing
   format_values
   parse_values
   format_validation
   parse_validation

.. currentmodule:: pulserver.ir

.. autosummary::
   :toctree: generated
   :nosignatures:

   plan_waves
   SequencerTiming
   WaveBudget
   Grouping
   VendorProfile
   read_vendor
   playout

.. autosummary::
   :toctree: generated
   :nosignatures:

   convert
   check_limits
   CheckLimits
   segmentation
   played_blocks
   chain_files

.. currentmodule:: pulserver.mrd

.. autosummary::
   :toctree: generated
   :nosignatures:

   has_acquisition_flag
   acquisition_label
   AcquisitionBucket
   EncodingSpace
   user_parameter
   diffusion_table

.. autosummary::
   :toctree: generated
   :nosignatures:
   :template: autosummary/enum.rst

   AcquisitionFlag

.. currentmodule:: pulserver.protocol

.. autosummary::
   :toctree: generated
   :nosignatures:

   UIParam

.. autosummary::
   :toctree: generated
   :nosignatures:
   :template: autosummary/enum.rst

   TEPreset
   TRPreset
   ConfigKey
   UserKey
   SequenceType
   ImagingMode
   PreparationType
   TriggerType
   Excitation

.. currentmodule:: pulserver.proxy

.. autosummary::
   :toctree: generated
   :nosignatures:

   ReconProxy
   ReconServer
   DicomReceiver
   LocalReconstruction
   Design
   DesignIntake
   SequenceTable
   enrich_header
   enrich_acquisition

.. currentmodule:: pulserver.recon

.. autosummary::
   :toctree: generated
   :nosignatures:

   ReconPlugin
   Gadget
   load_recon_plugin
   ZeroFillAsymmetricEcho
   CompressChannels
   Prewhiten
   RemoveReadoutOversampling
   ReconContext
   ExamCache
   ExamImage
   coil_maps
   MissingCalibration
   CoilCompression
   Corrections
   ReconData
   ReconBuffer
   ReconResult

.. currentmodule:: pulserver.tools

.. autosummary::
   :toctree: generated
   :nosignatures:

   dummy_count
   pixel_bandwidth
   readout_bandwidth
   imaging_readout
   heaviest_encoding
   design_clear_of_forbidden_bands
   memoized
   saturation_band_entries
   saturation_band_arguments

.. currentmodule:: pulserver.validate

.. autosummary::
   :toctree: generated
   :nosignatures:

   validate

.. currentmodule:: pulserver.virtual

.. autosummary::
   :toctree: generated
   :nosignatures:

   simulate
   RigidMotion
   Girf
   ReceiveNoise
   PhysiologicalField
   Scan
   Phantom
   BrainWeb
   Ellipse
   localizer
   Coil
   COILS
   send_series
   write_series
   Console

