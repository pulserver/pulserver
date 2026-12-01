/*
 * Walk a cache with the block cursor, as a scan loop does, and print the
 * input trigger each segment instance waits for: one
 * "instance <subsequence> <position> <channel>" line per instance, at the
 * execution-stream position of its first block, with -1 where it waits for
 * none.  Compiled by tests/test_ir.py with the scanner's word size and vendor.
 */

#include <stdio.h>

#include "pulseg.h"
#include "pulseg_cache.h"

int main(int argc, char **argv)
{
    pulseg_collection *coll = NULL;
    pulseg_cursor_info cur = PULSEG_CURSOR_INFO_INIT;
    int rc;

    if (argc < 2)
    {
        fprintf(stderr, "usage: %s <seq_path>\n", argv[0]);
        return 2;
    }
    rc = pulseg_load_scanloop_cache(&coll, argv[1]);
    if (PULSEG_FAILED(rc))
    {
        fprintf(stderr, "load failed rc=%d\n", rc);
        return 1;
    }
    pulseg_cursor_reset(coll);
    while ((rc = pulseg_cursor_advance(coll, &cur)) == PULSEG_CURSOR_BLOCK)
    {
        if (!cur.segment_start)
            continue;
        printf("instance %d %d %d\n", cur.subseq_idx, cur.scan_pos,
               pulseg_get_instance_trigger_channel(coll, cur.subseq_idx, cur.scan_pos));
    }
    printf("past_the_stream %d\n",
           pulseg_get_instance_trigger_channel(coll, 0, 1 << 30));
    pulseg_collection_free(coll);
    return PULSEG_FAILED(rc) ? 1 : 0;
}
