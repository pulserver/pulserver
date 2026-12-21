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
   Protocol
   load_sequence_plugin
   Float
   Int
   Choice
   Flag
   Evaluation
   DesignPeriod
   design_period
   RfLayout
   GradLayout
   GradRepetition
   load_exam
   set_recon_parameters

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

   Parameter
   Validation
   Display
   format_listing
   parse_listing
   format_values
   parse_values
   format_validation
   parse_validation

.. autosummary::
   :toctree: generated
   :nosignatures:
   :template: autosummary/enum.rst

   Kind
   InputMode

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

   check_limits
   CheckLimits
   convert
   chain_files
   segmentation
   played_blocks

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
   ORIENTATIONS

.. autosummary::
   :toctree: generated
   :nosignatures:
   :template: autosummary/enum.rst

   UserKey
   ConfigKey
   SequenceType
   ImagingMode
   PreparationType
   TriggerType
   Excitation
   TEPreset
   TRPreset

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
   ReconContext
   ReconData
   ReconResult
   ReconBuffer
   Gadget
   Prewhiten
   CompressChannels
   ZeroFillAsymmetricEcho
   RemoveReadoutOversampling
   coil_maps
   CoilSensitivities
   volume_coil_maps
   CoilCompression
   MissingCalibration
   ExamCache
   ExamImage
   Corrections
   load_recon_plugin
   write_reconstruction_outputs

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

   Console
   Phantom
   BrainWeb
   Ellipse
   localizer
   Coil
   COILS
   simulate
   Scan
   write_series
   send_series
   RigidMotion
   Girf
   ReceiveNoise
   PhysiologicalField

