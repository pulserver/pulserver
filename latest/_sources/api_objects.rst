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
   ScannerSequence
   load_plugin
   load_exam
   design_period
   option
   OptionParam
   OptionError
   recon_parameters
   RECON_PARAMETERS
   RfLayout
   RfControl
   GradLayout
   GradRepetition
   GradShape
   GradControl
   TimeParam
   FloatParam
   IntParam
   BoolParam
   ChoiceParam
   StringListParam
   AveragesParam
   FrequencyDirectionParam
   StatedParam
   ConfigParam
   Description

.. currentmodule:: pulserver.host

.. autosummary::
   :toctree: generated
   :nosignatures:

   call
   DesignStore
   prune
   design_identity
   design_id

.. currentmodule:: pulserver.ir

.. autosummary::
   :toctree: generated
   :nosignatures:

   convert
   prescribe
   check
   CheckLimits
   sar_ratios
   SarRatio
   spl_levels
   SplLevels
   played_rf
   summary
   play
   plan_waves
   played_time
   SequencerTiming
   PlayedTime
   WaveBudget
   Grouping
   VendorProfile
   read_vendor
   Quantity
   sample_wave
   playout
   Prescan
   channel_drives
   receive_calibration
   receive_calibration_sequence
   gradient_stretch
   heaviest_repetitions
   chain
   cache_path

.. autosummary::
   :toctree: generated
   :nosignatures:
   :template: autosummary/enum.rst

   Format

.. currentmodule:: pulserver.mrd

.. autosummary::
   :toctree: generated
   :nosignatures:

   has_acquisition_flag
   acquisition_label
   acquisition_labels
   AcquisitionBucket
   AcquisitionBucketStats
   MrdMetadata
   EncodingSpace
   LOOP_COUNTERS
   user_parameter
   max_stored_value
   diffusion_table
   ACCELERATION_PER_SOLVE
   DIFFUSION_TABLE
   coil_combine
   center_crop
   as_numpy
   read_chain
   SequenceDefinitions
   ReadoutTable

.. autosummary::
   :toctree: generated
   :nosignatures:
   :template: autosummary/enum.rst

   AcquisitionFlag

.. currentmodule:: pulserver.protocol

.. autosummary::
   :toctree: generated
   :nosignatures:

   Parameter
   ProtocolKey
   UIParam
   PRESCRIPTION
   FOV_OFFSET
   FOV_ROTATION
   prescribed_offset
   prescribed_rotation
   PROTOCOL_BEGIN
   PROTOCOL_END
   format_listing
   parse_listing
   format_values
   parse_values
   format_prescription
   parse_prescription
   Validation
   Display
   parse_display
   format_validation
   parse_validation
   RfDefinitionRecord
   format_rf_definitions
   parse_rf_definitions
   RfLayoutRecord
   format_rf_layout
   parse_rf_layout
   GradLayoutRecord
   GradShapeRecord
   GradRepetitionRecord
   format_grad_layout
   parse_grad_layout
   format_tr_padding
   parse_tr_padding
   DesignPeriod
   parse_design_periods

.. autosummary::
   :toctree: generated
   :nosignatures:
   :template: autosummary/enum.rst

   Kind
   InputMode
   TEPreset
   TRPreset
   FloatKey
   IntKey
   BoolKey
   EnumKey
   ConfigKey
   UserKey
   UserNameKey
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
   DesignCache
   Design
   SCAN_PARAMETER
   DESIGN_PARAMETER
   DesignIntake
   SequenceTable
   TableSpace
   enrich_header
   enrich_acquisition

.. currentmodule:: pulserver.recon

.. autosummary::
   :toctree: generated
   :nosignatures:

   ReconPlugin
   Gadget
   load_plugin
   AsymmetricEcho
   CompressChannels
   Prewhiten
   RemoveReadoutOversampling
   ReconContext
   ExamCache
   ExamImage
   B0_MAP
   B1_MAP
   COIL_SENSITIVITIES
   NOISE_COVARIANCE
   EXAM_ARTIFACTS
   coil_maps
   volume_coil_maps
   CoilSensitivities
   MissingCalibration
   CoilCompression
   Corrections
   fermi_filtered
   gradient_unwarped
   IntensityCorrection
   ReconData
   ReconBuffer
   ReconResult
   figure_rgb

.. currentmodule:: pulserver.tools

.. autosummary::
   :toctree: generated
   :nosignatures:

   OWN
   SHARED
   PLACED
   WAVE
   OPTIONS
   LINE_SPACING
   user_entries
   wave_entries
   band_entries
   slab
   shortest_at_zero
   explicit_bands
   band_clear_tr
   sar_burst
   arguments
   achieved
   extremes
   edge
   axis_views
   nyquist_spokes
   turned
   DIRECTIONS
   waved
   three_d
   dummies
   packets
   repetitions_of
   count_excitations
   first_readout
   pixel_bandwidth
   bandwidth_note
   rf_layout
   rf_power
   grad_repetition
   SolvedTrain
   bounding_train
   solved_train
   check_centre_first
   one_train
   echo_train_layout
   STACK_PRESCANS
   FIELD_PAIR
   stack_prescans
   stretched_pair

.. currentmodule:: pulserver.validate

.. autosummary::
   :toctree: generated
   :nosignatures:

   validate
   Comparison
   ChannelAgreement
   gradient_tolerance_mt_per_m
   read_waveform_xml
   PlayedWaveforms
   VENDORS

.. currentmodule:: pulserver.virtual

.. autosummary::
   :toctree: generated
   :nosignatures:

   simulate
   FourierPlayer
   Tissue
   RigidMotion
   Girf
   ReceiveNoise
   PhysiologicalField
   COIL_NOISE
   Scan
   Chunk
   SAMPLE_RATE
   export
   Phantom
   BrainWeb
   Ellipse
   localizer
   Coil
   COILS
   send
   record
   Console

