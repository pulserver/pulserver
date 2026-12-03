/**
 * @file pulseg_error.c
 * @brief Error-code messages, fix hints, and diagnostic formatting.
 *
 * pulseg_format_error() is what a consumer surfaces to the user: the message
 * for the code, the hint for how to fix it, and whatever context the failing
 * pass wrote into the diagnostic.
 */

#include <stdarg.h>
#include <stdio.h>
#include <string.h>

#include "pulseg_internal.h"

/* ================================================================== */
/*  Diagnostic init                                                   */
/* ================================================================== */
void pulseg_diagnostic_init(pulseg_diagnostic *diag)
{
    if (!diag)
        return;
    diag->code = PULSEG_SUCCESS;
    diag->message[0] = '\0';
}

/* The text one call formats: fixed words and numbers, never a %s, so it
 * stays well under this whatever the values. */
#define PULSEG__DIAG_LINE_LEN (4 * PULSEG_DIAG_MSG_LEN)

void pulseg__diag_printf(pulseg_diagnostic *diag, const char *fmt, ...)
{
    char line[PULSEG__DIAG_LINE_LEN];
    va_list ap;
    size_t used, room, length;
    int written;

    if (!diag)
        return;
    /* Successive calls append, and what does not fit is cut: a conversion
     * leaves a note for each subsequence whose RF varies, so a chain's notes
     * add up past the message. C89 has no vsnprintf. */
    used = strlen(diag->message);
    if (used >= PULSEG_DIAG_MSG_LEN - 1)
        return;
    va_start(ap, fmt);
    written = vsprintf(line, fmt, ap);
    va_end(ap);
    if (written <= 0)
        return;
    room = PULSEG_DIAG_MSG_LEN - 1 - used;
    length = (size_t)written < room ? (size_t)written : room;
    memcpy(diag->message + used, line, length);
    diag->message[used + length] = '\0';
}

/* ================================================================== */
/*  Error messages                                                     */
/* ================================================================== */
const char *pulseg_get_error_message(int code)
{
    switch (code)
    {
    case PULSEG_SUCCESS:
        return "Success";
    case PULSEG_ERR_NULL_POINTER:
        return "Required pointer argument is NULL";
    case PULSEG_ERR_INVALID_ARGUMENT:
        return "Invalid argument value";
    case PULSEG_ERR_ALLOC_FAILED:
        return "Memory allocation failed";
    case PULSEG_ERR_FILE_NOT_FOUND:
        return "Sequence file not found or could not be opened";
    case PULSEG_ERR_FILE_READ_FAILED:
        return "Error reading from sequence file";
    case PULSEG_ERR_UNSUPPORTED_VERSION:
        return "Unsupported sequence file version (requires >= 1.5.0)";
    case PULSEG_ERR_RASTER_MISMATCH:
        return "System and sequence raster times are not integer multiples";
    case PULSEG_ERR_SIGNATURE_MISMATCH:
        return "MD5 signature verification failed";
    case PULSEG_ERR_SIGNATURE_MISSING:
        return "Sequence file has no [SIGNATURE] section or stored hash";
    case PULSEG_ERR_RASTER_ALIGNMENT:
        return "An event time does not land on the system raster it is played against";
    case PULSEG_ERR_BLOCK_DURATION_OVERRUN:
        return "A block event extends past the end of its block";
    case PULSEG_ERR_INDEX:
        return "Index out of range";
    case PULSEG_ERR_TOO_MANY_GRAD_SHOTS:
        return "Number of waveform shots exceeds maximum allowed";
    case PULSEG_ERR_SEG_TOO_MANY_ADC_VARIANTS:
        return "A segment is played with too many distinct readout patterns";
    case PULSEG_ERR_SEG_TOO_MANY_PULSE_VARIANTS:
        return "A segment is played with too many distinct pulse patterns";
    case PULSEG_ERR_TR_NO_BLOCKS:
        return "Sequence contains no blocks";
    case PULSEG_ERR_SEG_NONZERO_START_GRAD:
        return "TR does not start with zero gradient amplitude";
    case PULSEG_ERR_SEG_NONZERO_END_GRAD:
        return "TR does not end with zero gradient amplitude";
    case PULSEG_ERR_SEG_NO_SEGMENTS_FOUND:
        return "No segment boundaries could be identified in TR";
    case PULSEG_ERR_WAVE_MEMORY:
        return "The waves fit waveform memory neither all at once nor in a ring of slots "
               "per position";
    case PULSEG_ERR_WAVE_LOADING:
        return "A segment instance's waves cannot be loaded before it starts";
    case PULSEG_ERR_WAVE_BUDGET:
        return "The cache lays its waves out for another waveform-memory budget";
    case PULSEG_ERR_SEG_ROTATION_MID_GRADIENT:
        return "Rotation state changes across a live gradient (no zero-gradient junction)";
    case PULSEG_ERR_SEG_GAP_UNCOVERED:
        return "A segment instance cannot keep the time its file states: the sequencer's gap "
               "after it falls neither in the silence it ends on nor in a pure delay after it";
    case PULSEG_ERR_SEG_PACK_GRADIENT:
        return "A packed section starts or ends where a gradient is not at rest";
    case PULSEG_ERR_SEG_PACK_ROTATION:
        return "The prescription rotation (NOROT or PMC) changes inside a packed section";
    case PULSEG_ERR_SEG_PACK_CUT:
        return "A segment boundary falls inside a packed section, or a segment runs across "
               "a section's start or end";
    case PULSEG_ERR_SEG_OUTPUT_PAST_END:
        return "A digital output keeps the playout busy past the end of its segment instance";
    case PULSEG_ERR_MECH_RESONANCES_NO_WAVEFORM:
        return "No waveform data for mechanical resonance analysis";
    case PULSEG_ERR_MECH_RESONANCES_VIOLATION:
        return "mech-res exceeded";
    case PULSEG_ERR_PNS_INVALID_PARAMS:
        return "Invalid PNS parameters";
    case PULSEG_ERR_PNS_INVALID_CHRONAXIE:
        return "Invalid chronaxie value for PNS";
    case PULSEG_ERR_PNS_INVALID_RHEOBASE:
        return "Invalid rheobase value for PNS";
    case PULSEG_ERR_PNS_NO_WAVEFORM:
        return "No waveform data for PNS analysis";
    case PULSEG_ERR_PNS_FFT_FAILED:
        return "FFT convolution failed during PNS analysis";
    case PULSEG_ERR_PNS_THRESHOLD_EXCEEDED:
        return "PNS threshold exceeded";
    case PULSEG_ERR_MAX_GRAD_EXCEEDED:
        return "gmax exceeded";
    case PULSEG_ERR_NOT_IMPLEMENTED:
        return "Functionality not yet implemented";
    case PULSEG_ERR_GRAD_DISCONTINUITY:
        return "gstep exceeded";
    case PULSEG_ERR_MAX_SLEW_EXCEEDED:
        return "gslew exceeded";
    case PULSEG_ERR_CONSISTENCY_SEG_MISMATCH:
        return "Block definition IDs do not match segment table";
    case PULSEG_ERR_CONSISTENCY_RF_PERIODIC:
        return "RF amplitude pattern is not periodic across canonical TRs";
    case PULSEG_ERR_CONSISTENCY_RF_SHIM_PERIODIC:
        return "RF shim ID pattern is not periodic across canonical TRs";
    case PULSEG_ERR_CONSISTENCY_PTX_RF_PERIODIC:
        return "pTx RF pulse pattern is not periodic across canonical TRs";
    default:
        return "Unknown error";
    }
}

/* ================================================================== */
/*  Error hints                                                       */
/* ================================================================== */
const char *pulseg_get_error_hint(int code)
{
    switch (code)
    {
    case PULSEG_SUCCESS:
        return "";
    case PULSEG_ERR_RASTER_MISMATCH:
        return "System raster times and sequence-defined raster times must be "
               "integer multiples of each other for piecewise-constant "
               "interpolation to produce correct waveforms.";
    case PULSEG_ERR_SIGNATURE_MISMATCH:
        return "The .seq file content does not match its stored MD5 hash. "
               "The file may have been modified after export.";
    case PULSEG_ERR_SIGNATURE_MISSING:
        return "The .seq file does not contain a [SIGNATURE] section. "
               "Re-export the sequence to include a signature.";
    case PULSEG_ERR_SEG_NONZERO_START_GRAD:
    case PULSEG_ERR_SEG_NONZERO_END_GRAD:
        return "Each segment must begin and end with gradient amplitudes that can "
               "ramp to/from zero within one gradient raster.";
    case PULSEG_ERR_SEG_GAP_UNCOVERED:
        return "End the segment on at least the sequencer's gap, tail and margin of silence "
               "after its last gradient, RF pulse or readout, or follow it with a pure delay "
               "long enough to give the gap back; a segment is cut only at the last join at "
               "rest between a readout and the next RF pulse, so a train with no such join "
               "plays as one segment, and so does a train marked with PACK_START and "
               "PACK_END.";
    case PULSEG_ERR_SEG_PACK_GRADIENT:
        return "Set PACK_START on a block that opens with every gradient at rest and "
               "PACK_END on a block that closes with every gradient at rest.";
    case PULSEG_ERR_SEG_PACK_ROTATION:
        return "A segment plays under one rotation matrix: end the section before the "
               "NOROT or PMC label changes and open another after it.";
    case PULSEG_ERR_SEG_PACK_CUT:
        return "In a motion-corrected sequence a navigator plays as a segment of its own: "
               "keep navigator blocks out of packed sections, or pack a navigator alone.";
    case PULSEG_ERR_SEG_OUTPUT_PAST_END:
        return "End the output trigger earlier, or follow it with enough blocks in its "
               "segment to cover the time the playout keeps busy after it.";
    case PULSEG_ERR_TOO_MANY_GRAD_SHOTS:
        return "The sequence contains a waveform with more than 16 distinct waveform shapes.";
    case PULSEG_ERR_SEG_TOO_MANY_ADC_VARIANTS:
        return "One segment is played with more distinct combinations of ADC events "
               "than the scanner can hold prepared, because each combination needs a "
               "segment of its own to bind its receive filters. Reuse one ADC "
               "structure across repetitions, or split the readouts into separate "
               "subsequences.";
    case PULSEG_ERR_SEG_TOO_MANY_PULSE_VARIANTS:
        return "One segment is played with more distinct combinations of RF and "
               "gradient events than the scanner can hold prepared, because each "
               "combination needs a segment of its own. Vary a pulse by its "
               "amplitude, phase or frequency rather than its shape, or split the "
               "repetitions into separate subsequences.";
    case PULSEG_ERR_WAVE_MEMORY:
        return "A rotation extension, or a gradient shape a segment position plays in some "
               "instances only, puts a block's gradients into waves of their own. Reuse one "
               "rotation, one ratio between the gradients it turns and one shape across more "
               "blocks, or split the scan into subsequences.";
    case PULSEG_ERR_WAVE_LOADING:
        return "The segment instances before the one named are too short to load its "
               "waves. Lengthen them, give the playout more slots per position, or let "
               "fewer positions of that segment play waves.";
    case PULSEG_ERR_WAVE_BUDGET:
        return "Convert the sequence with the playout's budget: its waveform memory, "
               "gradient raster, load rate, headroom and slots per position.";
    case PULSEG_ERR_MAX_GRAD_EXCEEDED:
        return "The gradient sum-of-squares amplitude exceeds the system limit. "
               "See diagnostic message for details.";
    case PULSEG_ERR_NOT_IMPLEMENTED:
        return "This functionality is not yet implemented.";
    case PULSEG_ERR_GRAD_DISCONTINUITY:
        return "The gradient amplitude step between consecutive blocks exceeds "
               "the maximum allowed by the slew rate and raster time. "
               "See diagnostic message for details.";
    case PULSEG_ERR_RASTER_ALIGNMENT:
        return "Every delay, duration, ramp and dwell must be an integer multiple of "
               "the scanner raster it is played against: RF and ADC start times on the "
               "RF raster, gradient times on the gradient raster, ADC dwell on the ADC "
               "raster, block durations on the block duration raster. "
               "See diagnostic message for the event and the offending value.";
    case PULSEG_ERR_BLOCK_DURATION_OVERRUN:
        return "An RF, gradient or ADC event runs past the end of the block that "
               "holds it. A block longer than its events is fine; a block shorter "
               "than them is not playable. See diagnostic message for details.";
    case PULSEG_ERR_MAX_SLEW_EXCEEDED:
        return "A gradient waveform exceeds the per-axis slew rate limit "
               "(derated by 1/sqrt(3) for rotation safety). "
               "See diagnostic message for details.";
    case PULSEG_ERR_CONSISTENCY_SEG_MISMATCH:
        return "Segment definitions are inconsistent with block table. "
               "Try scaling gradients to eps instead of zero to preserve "
               "gradient continuity across segment boundaries";
    case PULSEG_ERR_CONSISTENCY_RF_PERIODIC:
        return "RF amplitudes differ between canonical TR instances that should "
               "be identical. If variable flip angles across canonical units are intended, "
               "split volumes into separate subsequences";
    case PULSEG_ERR_CONSISTENCY_RF_SHIM_PERIODIC:
        return "RF shim IDs differ between canonical TR instances that should "
               "be identical. If variable shimming across canonical units is intended, "
               "split volumes into separate subsequences";
    case PULSEG_ERR_CONSISTENCY_PTX_RF_PERIODIC:
        return "A pTx RF pulse (several channels, or an RF shim) differs between "
               "canonical TR instances that should be identical. Play interleaved "
               "pulses within one hyper-TR, and sequential ones in chained subsequences";
    default:
        return "Check sequence design for structural consistency.";
    }
}
