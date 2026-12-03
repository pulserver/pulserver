/*
 * Append notes to a diagnostic past its capacity, as a conversion appends one
 * for each subsequence whose RF varies: the message keeps the notes that fit,
 * is cut at its last character, and nothing past it is written.  The
 * diagnostic is followed by a guard band in one object, so a write past the
 * message lands in the guard.  Exits non-zero and names the check on the
 * first that fails.
 */

#include <stdio.h>
#include <string.h>

#include "pulseg.h"
#include "pulseg_internal.h"

#define NOTES 8
#define GUARD_LEN 64
#define GUARD_BYTE 0x5a
#define NOTE                                                                  \
    "RF amplitude varies (TR %d block %d: %.6g vs %.6g at TR %d); using "     \
    "positional-max safety envelope\n"

typedef struct guarded
{
    pulseg_diagnostic diag;
    unsigned char guard[GUARD_LEN];
} guarded;

int main(void)
{
    guarded g;
    char first[PULSEG_DIAG_MSG_LEN];
    size_t length;
    int i, failures = 0;

    memset(&g, GUARD_BYTE, sizeof g);
    pulseg_diagnostic_init(&g.diag);
    for (i = 0; i < NOTES; ++i)
        pulseg__diag_printf(&g.diag, NOTE, i + 1, 0, 0.5, 0.25, 0);

    length = strlen(g.diag.message);
    if (length != PULSEG_DIAG_MSG_LEN - 1)
    {
        fprintf(stderr, "FAIL length: expected %d got %lu\n", PULSEG_DIAG_MSG_LEN - 1,
                (unsigned long)length);
        ++failures;
    }
    sprintf(first, NOTE, 1, 0, 0.5, 0.25, 0);
    if (strncmp(g.diag.message, first, strlen(first)) != 0)
    {
        fprintf(stderr, "FAIL first note: %s\n", g.diag.message);
        ++failures;
    }
    for (i = 0; i < GUARD_LEN; ++i)
    {
        if (g.guard[i] != GUARD_BYTE)
        {
            fprintf(stderr, "FAIL guard: byte %d past the message written\n", i);
            ++failures;
            break;
        }
    }

    if (failures == 0)
        printf("ALL PASS\n");
    return failures == 0 ? 0 : 1;
}
